// SPDX-License-Identifier: GPL-2.0-only
/*
 * open_cdsp.c - Minimal clean-room Linux driver for open-cdsp on X1E80100.
 *
 * Exposes /dev/open-cdsp:
 *  - mmap offset 0x00000: 16 KB CDSP mailbox (PA 0x8b90_4000, uncached)
 *  - mmap offset 0x10000: 16 MB CDSP carveout arena (PA 0x8c00_0000)
 *  - OPEN_CDSP_IOC_SET_BW: votes CDSP->DDR interconnect bandwidth (NSP NoC -> EBI)
 *  - OPEN_CDSP_IOC_MAP_USER / UNMAP / SYNC_BUF: pins arbitrary multi-GB userspace
 *    buffers and maps them into CDSP's SMMU DMA domain as a contiguous IOVA.
 */

#include <linux/device.h>
#include <linux/delay.h>
#include <linux/ktime.h>
#include <linux/dma-buf.h>
#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/idr.h>
#include <linux/iopoll.h>
#include <linux/iommu.h>
#include <linux/sizes.h>
#include <linux/interconnect.h>
#include <linux/io.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/of.h>
#include <linux/of_device.h>
#include <linux/platform_device.h>
#include <linux/pm_domain.h>
#include <linux/pm_runtime.h>
#include <linux/remoteproc.h>
#include <linux/scatterlist.h>
#include <linux/slab.h>
#include <linux/uaccess.h>

#include "open_cdsp_uapi.h"

#define CDSP_DEV_NAME     "32300000.remoteproc"
#define CDSP_MAX_CBS      12
#define CDSP_CB_MAX_BYTES (3584ULL << 20) /* 3.5 GiB per 4 GiB SMMU CB -> 42 GiB total */
#define CDSP_MBOX_PA      0x8b904000ULL
#define CDSP_MBOX_SIZE    0x4000ULL
#define CDSP_ARENA_PA     0x8c000000ULL
#define CDSP_ARENA_SIZE   0x1000000ULL /* 16 MB */
#define MAX_ICC_PATHS     4

struct open_cdsp_buf {
	bool weights_only;
	bool is_phys;
	bool is_dmabuf;
	int cb_idx;
	struct device *dma_dev;
	struct sg_table sgt;
	struct dma_buf *dmabuf;
	struct dma_buf_attachment *attach;
	struct sg_table *dmabuf_sgt;
	struct page **pages;
	unsigned long nr_pages;
	struct page *phys_page;
	unsigned int phys_order;
	phys_addr_t phys_addr;
	dma_addr_t iova;
	size_t size;
};

struct open_cdsp_ctx {
	bool render_ready, hidpi, mapped, released;
	bool arena_is_wb;
	ktime_t next_render;
	struct list_head node;
	struct open_cdsp_bw_req bw;
	u64 arena_pa;
	struct device *arena_dev;
	void *arena_cpu;
	dma_addr_t arena_dma;
	int arena_cb;
	size_t arena_size;
	u64 windows[48];
	u32 win_next;
	struct mutex lock;
	struct idr bufs;
};

/* The SMMU context banks belong to the device, not to an open file. */
static struct {
	struct platform_device *cb_pdev[CDSP_MAX_CBS];
	struct device_node *cb_np[CDSP_MAX_CBS];
	size_t cb_mapped[CDSP_MAX_CBS];
} banks;

static struct device *g_cdsp_dev;
static struct platform_device *g_nsp_pdev;
static struct device *g_nsp_pd;
static DEFINE_MUTEX(g_power_lock);
static struct icc_path *g_icc_paths[MAX_ICC_PATHS];
static int g_num_icc;

/* Attach nsp power domain ONLY while /dev/open-cdsp is actively running (after remoteproc1 booted) */
static void open_cdsp_set_nsp_boost(bool enable)
{
	mutex_lock(&g_power_lock);
	if (enable && !g_nsp_pd) {
		g_nsp_pdev = platform_device_alloc("open-cdsp-nsp", PLATFORM_DEVID_AUTO);
		if (g_nsp_pdev && platform_device_add(g_nsp_pdev) == 0) {
			g_nsp_pdev->dev.of_node = g_cdsp_dev->of_node;
			g_nsp_pd = dev_pm_domain_attach_by_name(&g_nsp_pdev->dev, "nsp");
			g_nsp_pdev->dev.of_node = NULL;
			if (IS_ERR_OR_NULL(g_nsp_pd)) {
				g_nsp_pd = NULL;
				platform_device_unregister(g_nsp_pdev);
				g_nsp_pdev = NULL;
			} else {
				int ret = pm_runtime_resume_and_get(g_nsp_pd);

				if (ret >= 0) {
					ret = dev_pm_genpd_set_performance_state(g_nsp_pd, 416);
					if (ret)
						pm_runtime_put_sync(g_nsp_pd);
				}
				if (ret < 0) {
					pr_warn("open_cdsp: NSP boost failed (%d), keeping base PLL\n", ret);
					dev_pm_domain_detach(g_nsp_pd, true);
					g_nsp_pd = NULL;
					platform_device_unregister(g_nsp_pdev);
					g_nsp_pdev = NULL;
				} else {
					pr_info("open_cdsp: nsp rail boosted to TURBO_L1 (416)\n");
				}
			}
		} else if (g_nsp_pdev) {
			platform_device_put(g_nsp_pdev);
			g_nsp_pdev = NULL;
		}
	} else if (!enable && g_nsp_pd) {
		dev_pm_genpd_set_performance_state(g_nsp_pd, 0);
		pm_runtime_put_sync(g_nsp_pd);
		dev_pm_domain_detach(g_nsp_pd, true);
		g_nsp_pd = NULL;
		if (g_nsp_pdev) {
			platform_device_unregister(g_nsp_pdev);
			g_nsp_pdev = NULL;
		}
	}
	mutex_unlock(&g_power_lock);
}

/* X1E can retain stale translations when a live compute bank reuses
 * an IOVA for a new client. Invalidate once per mapping before the DSP
 * sees the address. Keep this out of the matrix submission path.
 */
static void refresh_bank(struct device *dev)
{
	struct iommu_domain *domain = iommu_get_domain_for_dev(dev);

	if (domain)
		iommu_flush_iotlb_all(domain);
}

/* Read-only pins are private to the checked graph weight operand. */
static struct open_cdsp_buf *regular_buffer(struct open_cdsp_ctx *ctx, u32 id)
{
	struct open_cdsp_buf *b = idr_find(&ctx->bufs, id);
	return b && !b->weights_only ? b : NULL;
}

static void open_cdsp_free_buf(struct open_cdsp_buf *buf)
{
	if (!buf)
		return;
	if (buf->is_phys) {
		if (buf->phys_page)
			__free_pages(buf->phys_page, buf->phys_order);
		kfree(buf);
		return;
	}
	if (buf->is_dmabuf) {
		if (buf->dmabuf_sgt)
			dma_buf_unmap_attachment_unlocked(buf->attach, buf->dmabuf_sgt,
							  DMA_BIDIRECTIONAL);
		if (buf->attach)
			dma_buf_detach(buf->dmabuf, buf->attach);
		if (buf->dmabuf)
			dma_buf_put(buf->dmabuf);
		kfree(buf);
		return;
	}
	dma_unmap_sgtable(buf->dma_dev ? buf->dma_dev : g_cdsp_dev,
			  &buf->sgt, buf->weights_only ? DMA_TO_DEVICE : DMA_BIDIRECTIONAL, 0);
	sg_free_table(&buf->sgt);
	unpin_user_pages_dirty_lock(buf->pages, buf->nr_pages, !buf->weights_only);
	kvfree(buf->pages);
	kfree(buf);
}

static const char * const g_cb_dt_paths[CDSP_MAX_CBS] = {
	"/soc@0/remoteproc@32300000/glink-edge/fastrpc/compute-cb@1",
	"/soc@0/remoteproc@32300000/glink-edge/fastrpc/compute-cb@2",
	"/soc@0/remoteproc@32300000/glink-edge/fastrpc/compute-cb@3",
	"/soc@0/remoteproc@32300000/glink-edge/fastrpc/compute-cb@4",
	"/soc@0/remoteproc@32300000/glink-edge/fastrpc/compute-cb@5",
	"/soc@0/remoteproc@32300000/glink-edge/fastrpc/compute-cb@6",
	"/soc@0/remoteproc@32300000/glink-edge/fastrpc/compute-cb@7",
	"/soc@0/remoteproc@32300000/glink-edge/fastrpc/compute-cb@8",
	"/soc@0/remoteproc@32300000/glink-edge/fastrpc/compute-cb@10",
	"/soc@0/remoteproc@32300000/glink-edge/fastrpc/compute-cb@11",
	"/soc@0/remoteproc@32300000/glink-edge/fastrpc/compute-cb@12",
	"/soc@0/remoteproc@32300000/glink-edge/fastrpc/compute-cb@13",
};

static const u64 g_cb_sids[CDSP_MAX_CBS] = {
	1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13
};

static struct device *open_cdsp_get_cb_dev(size_t need_bytes, int *out_idx)
{
	struct platform_device *pdev;
	struct device_node *np;
	int c, ret;

	for (c = 0; c < CDSP_MAX_CBS; c++) {
		if (banks.cb_mapped[c] + need_bytes <= CDSP_CB_MAX_BYTES)
			break;
	}
	if (c >= CDSP_MAX_CBS)
		return NULL;

	if (!banks.cb_pdev[c]) {
		char dev_name[32];

		np = of_find_node_by_path(g_cb_dt_paths[c]);
		if (!np) {
			pr_err("open_cdsp: DT node %s not found\n", g_cb_dt_paths[c]);
			return NULL;
		}
		snprintf(dev_name, sizeof(dev_name), "open-cdsp-cb%llu", g_cb_sids[c]);
		pdev = platform_device_alloc(dev_name, PLATFORM_DEVID_AUTO);
		if (!pdev) {
			of_node_put(np);
			return NULL;
		}
		pdev->dev.of_node = np;
		ret = platform_device_add(pdev);
		if (ret) {
			pr_err("open_cdsp: platform_device_add(cb%d) failed: %d\n", c + 1, ret);
			platform_device_put(pdev);
			of_node_put(np);
			return NULL;
		}
		ret = of_dma_configure(&pdev->dev, np, true);
		if (ret) {
			pr_err("open_cdsp: of_dma_configure(cb%d) failed: %d\n", c + 1, ret);
			platform_device_unregister(pdev);
			of_node_put(np);
			return NULL;
		}
		dma_set_mask_and_coherent(&pdev->dev, DMA_BIT_MASK(32));
		dma_set_max_seg_size(&pdev->dev, UINT_MAX);
		banks.cb_pdev[c] = pdev;
		banks.cb_np[c] = np;
		pr_info("open_cdsp: attached compute-cb@%llu SMMU (PA[35:32]=%llu)\n",
			g_cb_sids[c], g_cb_sids[c]);
	}

	*out_idx = c;
	return &banks.cb_pdev[c]->dev;
}

/* Serialize the single mailbox, active TLB window and shared power votes.
 * When both locks are needed, acquire ctx->lock before session_lock.
 */
static DEFINE_MUTEX(session_lock);
static atomic_t compute_waiters = ATOMIC_INIT(0);
static unsigned int clients;
static bool draining;
module_param(draining, bool, 0600);
MODULE_PARM_DESC(draining, "Reject new sessions while existing clients finish");

/*
 * A/B experiment switch: report only legacy caps (no features, formats 0-3)
 * regardless of firmware, so a modern hook takes the same legacy descriptor
 * path on old and new firmware. Writable at runtime:
 * /sys/module/open_cdsp/parameters/legacy_caps
 */
static bool legacy_caps;
module_param(legacy_caps, bool, 0644);
MODULE_PARM_DESC(legacy_caps, "Report legacy-only caps (features=0, formats 0-3) for A/B tests");
static unsigned int poll_spin_us = 1000;
module_param(poll_spin_us, uint, 0644);
MODULE_PARM_DESC(poll_spin_us, "Initial cpu_relax spin window (us) before sleeping in cdsp_cmd");
static unsigned int q6_pll_l = 0x49;
module_param(q6_pll_l, uint, 0644);
MODULE_PARM_DESC(q6_pll_l, "Target Q6 PLL L-value (0=keep, 0x49=1401.6 MHz verified on TURBO_L1)");
static u32 cur_pll_l;
static unsigned int poll_sleep_us = 50;
module_param(poll_sleep_us, uint, 0644);
MODULE_PARM_DESC(poll_sleep_us, "usleep_range min duration (us) after spin window (0 = pure spin)");
static unsigned int adaptive_wait;
module_param(adaptive_wait, uint, 0644);
MODULE_PARM_DESC(adaptive_wait, "Sleep for a predicted wait window before polling CDSP ack (0=off)");
static LIST_HEAD(sessions);
static void *arena_wb_map;
static int arena_wb_users, arena_wc_users;
static struct open_cdsp_ctx *owner, *direct, *raw_owner;
static struct open_cdsp_ctx *inflight_ctx;
static u32 inflight_op, inflight_target;
static u64 inflight_bytes, inflight_start_ns;
#define CDSP_WAIT_OP_MAX 64
#define CDSP_WAIT_BUCKETS 5
static u64 wait_ema_ns[CDSP_WAIT_OP_MAX][CDSP_WAIT_BUCKETS];
static u64 wait_cmd_start_ns;

static int wait_bucket(u64 bytes)
{
	if (bytes < (1ULL << 20))
		return 0;
	if (bytes < (8ULL << 20))
		return 1;
	if (bytes < (64ULL << 20))
		return 2;
	if (bytes < (512ULL << 20))
		return 3;
	return 4;
}

static void wait_observe(u32 op, u64 bytes, u64 start_ns)
{
	u64 now, dt;
	int b;

	if (!READ_ONCE(adaptive_wait) || op >= CDSP_WAIT_OP_MAX)
		return;
	now = ktime_get_ns();
	dt = now > start_ns ? now - start_ns : 1;
	b = wait_bucket(bytes);
	if (!wait_ema_ns[op][b])
		wait_ema_ns[op][b] = dt;
	else
		wait_ema_ns[op][b] = (wait_ema_ns[op][b] * 3 + dt) / 4;
}
static bool hmx_ready;
static atomic64_t stat_busy_ns = ATOMIC64_INIT(0);
static atomic64_t stat_bytes   = ATOMIC64_INIT(0);
static atomic64_t stat_jobs    = ATOMIC64_INIT(0);
static atomic64_t stat_cycles  = ATOMIC64_INIT(0);
static atomic64_t stat_map_bytes = ATOMIC64_INIT(0);
static atomic64_t stat_map_2m    = ATOMIC64_INIT(0);
static atomic64_t stat_map_thp   = ATOMIC64_INIT(0);
static atomic64_t stat_map_nents = ATOMIC64_INIT(0);
static atomic64_t stat_map_calls = ATOMIC64_INIT(0);

static u64 contiguous_2m_bytes(struct page **pages, unsigned long nr_pages)
{
	const unsigned long chunk = (2u << 20) >> PAGE_SHIFT;
	u64 total = 0;
	unsigned long i = 0;

	while (i + chunk <= nr_pages) {
		unsigned long pfn = page_to_pfn(pages[i]);
		unsigned long j = 1;

		if (pfn & (chunk - 1)) {
			i++;
			continue;
		}
		while (j < chunk && page_to_pfn(pages[i + j]) == pfn + j)
			j++;
		if (j == chunk) {
			total += 2u << 20;
			i += chunk;
		} else {
			i++;
		}
	}
	return total;
}

static u64 transparent_huge_bytes(struct page **pages, unsigned long nr_pages)
{
	const unsigned long chunk = (2u << 20) >> PAGE_SHIFT;
	u64 total = 0;
	unsigned long i;

	for (i = 0; i + chunk <= nr_pages; i += chunk) {
		struct folio *folio = page_folio(pages[i]);

		if (folio_test_large(folio) && folio_order(folio) >= 9)
			total += 2u << 20;
	}
	return total;
}

static u64 active_pa = CDSP_ARENA_PA;
static void __iomem *mailbox;
static bool mailbox_fault;
static bool quarantine_module_held;

/* An unacknowledged op may still DMA. Never recycle the mailbox or DMA
 * mappings until remoteproc1 is offline and all client fds are closed.
 * Recovery is triggered explicitly via /sys/class/misc/open-cdsp/recover.
 */
static int quarantine_mailbox(u32 op, u32 target, int ret)
{
	if (!mailbox_fault) {
		u32 exc_mark = readl(mailbox + 0x618);
		u32 exc_htid = readl(mailbox + 0x78);
		u32 ssr = readl(mailbox + 0x54);
		u32 elr = readl(mailbox + 0x58);
		u32 badva = readl(mailbox + 0x5c);
		u32 t0 = readl(mailbox + 0x600);
		u32 t1 = readl(mailbox + 0x604);
		u32 t2 = readl(mailbox + 0x608);
		u32 t3 = readl(mailbox + 0x60c);
		u32 act_op = readl(mailbox + 0x610);
		u32 act_seq = readl(mailbox + 0x614);
		u32 ack = readl(mailbox + 0x34);

		WRITE_ONCE(mailbox_fault, true);
		if (!quarantine_module_held) {
			__module_get(THIS_MODULE);
			quarantine_module_held = true;
		}
		pr_err("open_cdsp: mailbox quarantined (op=%u seq=%u ack=%u err=%d); stop remoteproc and write 1 to recover\n",
		       op, target, ack, ret);
		pr_err("open_cdsp: diag active=(op=%u seq=%u) exc=(mark=0x%x htid=%u ssr=0x%x elr=0x%x badva=0x%x) thr=[0x%08x 0x%08x 0x%08x 0x%08x]\n",
		       act_op, act_seq, exc_mark, exc_htid, ssr, elr, badva, t0, t1, t2, t3);
	}
	return ret;
}

static int cdsp_wait_ack(u32 op, u32 target, u64 bytes, u64 start_ns)
{
	ktime_t start, deadline, spin_until;
	unsigned int spin_us, sleep_us;
	bool slept = false;
	u32 ack;

	/* Fast path: already complete (e.g. cached ping / TLB hit). */
	if (readl(mailbox + 0x34) == target)
		return 0;

	start = ktime_get();
	deadline = ktime_add_us(start, 5000000);

	/* Render work spans milliseconds: sleep immediately. */
	if (op == 29) {
		for (;;) {
			if (readl(mailbox + 0x34) == target)
				return 0;
			if (ktime_after(ktime_get(), deadline))
				return quarantine_mailbox(op, target, -ETIMEDOUT);
			usleep_range(200, 400);
		}
	}

	if (READ_ONCE(adaptive_wait) && op < CDSP_WAIT_OP_MAX) {
		u64 est = READ_ONCE(wait_ema_ns[op][wait_bucket(bytes)]);
		u64 rem_ns = 0;
		int tries;

		if (est) {
			for (tries = 0; tries < 8; tries++) {
				u64 now = ktime_get_ns();
				u64 elapsed = now > start_ns ? now - start_ns : 0;
				u64 sleep_us64 = ((est > elapsed ? est - elapsed : 0) * 7 / 10) / 1000;
				unsigned long extra;

				if (sleep_us64 < 10)
					break;
				if (sleep_us64 > 4000)
					sleep_us64 = 4000;
				extra = sleep_us64 / 8;
				if (extra < 5)
					extra = 5;
				usleep_range(sleep_us64, sleep_us64 + extra);
				slept = true;
				if (readl(mailbox + 0x34) == target) {
					wait_observe(op, bytes, start_ns);
					return 0;
				}
			}
			{
				u64 now = ktime_get_ns();
				u64 elapsed = now > start_ns ? now - start_ns : 0;

				rem_ns = est > elapsed ? est - elapsed : 0;
			}
		}
		if (slept) {
			/* Spin only over the small remainder of the prediction;
			 * fall back to short sleeps if the estimate ran low. */
			u64 want = rem_ns / 1000 + 64;

			if (want > 512)
				want = 512;
			if (want < 64)
				want = 64;
			spin_us = (unsigned int)want;
			sleep_us = READ_ONCE(poll_sleep_us);
			spin_until = ktime_add_us(ktime_get(), spin_us);
		} else {
			spin_us = READ_ONCE(poll_spin_us);
			sleep_us = READ_ONCE(poll_sleep_us);
			spin_until = ktime_add_us(start, spin_us);
		}
	} else {
		spin_us = READ_ONCE(poll_spin_us);
		sleep_us = READ_ONCE(poll_sleep_us);
		spin_until = ktime_add_us(start, spin_us);
	}

	/* Short cpu_relax() spin window without calling ktime_get() every iter. */
	if (spin_us || !sleep_us) {
		for (;;) {
			int i;

			for (i = 0; i < 32; i++) {
				ack = readl(mailbox + 0x34);
				if (ack == target) {
					wait_observe(op, bytes, start_ns);
					return 0;
				}
				cpu_relax();
			}
			if (ktime_after(ktime_get(), sleep_us ? spin_until : deadline)) {
				if (!sleep_us)
					return quarantine_mailbox(op, target, -ETIMEDOUT);
				break;
			}
		}
	}

	/* Long compute / MoE submit: yield CPU core while CDSP runs. */
	for (;;) {
		if (readl(mailbox + 0x34) == target) {
			wait_observe(op, bytes, start_ns);
			return 0;
		}
		if (ktime_after(ktime_get(), deadline))
			return quarantine_mailbox(op, target, -ETIMEDOUT);
		usleep_range(sleep_us, sleep_us * 2);
	}
}

static int cdsp_cmd_start(u32 op, u32 a, u32 b, u32 c, u32 *target)
{
	u32 seq;

	if (mailbox_fault)
		return -EIO;
	seq = readl(mailbox + 0x30);
	if (readl(mailbox + 0x34) != seq)
		return -EBUSY;
	writel_relaxed(op, mailbox + 0x38);
	writel_relaxed(a, mailbox + 0x3c);
	writel_relaxed(b, mailbox + 0x40);
	writel_relaxed(c, mailbox + 0x44);
	wait_cmd_start_ns = ktime_get_ns();
	writel(seq + 1, mailbox + 0x30);
	*target = seq + 1;
	return 0;
}

static int cdsp_drain_inflight(void)
{
	int ret;

	if (mailbox_fault)
		return -EIO;
	if (!inflight_ctx)
		return 0;
	ret = cdsp_wait_ack(inflight_op, inflight_target, inflight_bytes, inflight_start_ns);
	if (!ret)
		inflight_ctx = NULL;
	return ret;
}

static int cdsp_cmd(u32 op, u32 a, u32 b, u32 c, u64 bytes, u32 *result)
{
	u32 target;
	u64 start;
	int ret;

	ret = cdsp_cmd_start(op, a, b, c, &target);
	if (ret)
		return ret;
	start = wait_cmd_start_ns;
	ret = cdsp_wait_ack(op, target, bytes, start);
	if (ret)
		return ret;
	*result = readl(mailbox + 0x48);
	return 0;
}

/* Fixed X1E power sequence from the existing userspace HMX path.
 * No register addresses or firmware opcodes are accepted from userspace.
 */
static int cdsp_hmx_enable(void)
{
	static const u32 seq[] = {
		0x01a474f1U, 0xe9a9a6a7U, 0xc6aca5abU, 0x81e1a1b4U, 0xa380e0a0U,
		0x87e2a2bfU, 0x9fe68c94U, 0xbe858683U, 0xaf8b9eedU, 0x8ff4e489U,
		0xa88495b5U, 0xf120f275U, 0x01e3a474U, 0xe9a9a6a7U, 0xa5abeaaaU,
		0xb1b0c6acU, 0xf5b2b4b3U, 0xa081e1a1U, 0xbfa380e0U, 0x9487e2a2U,
		0x8c919392U, 0x839febe6U, 0x90e78586U, 0x8b9eedbeU, 0x89e58aafU,
		0xb58ff4e4U, 0x75a88495U, 0xbcbb20f2U, 0x9bb79cb8U, 0xaed09798U,
		0xbdad208eU, 0xbc9df0b6U, 0x20ba9cb9U, 0x0de6e552U, 0x466a3194U,
	};
	static const u32 setup[][2] = {
		{ 0x4bc, 0x6e }, { 0x4c0, 0x7a }, { 0x464, 0x7a }, { 0x460, 1 },
	};
	const u32 base = 0x323b0000;
	u32 res, i;
	int ret;

	for (i = 0; i < ARRAY_SIZE(seq); i++) {
		ret = cdsp_cmd(7, base + 0x550 + 4*i, seq[i], 0, 0, &res);
		if (ret || res)
			return ret ?: -EIO;
	}
	for (i = 0; i < ARRAY_SIZE(setup); i++) {
		ret = cdsp_cmd(7, base + setup[i][0], setup[i][1], 0, 0, &res);
		if (ret || res)
			return ret ?: -EIO;
	}
	for (i = 0; i < 200; i++) {
		ret = cdsp_cmd(6, base + 0x410, 0, 0, 0, &res);
		if (ret || res == 0xdeadbeef)
			return ret ?: -EIO;
		if (res & 1)
			break;
		usleep_range(100, 150);
	}
	ret = cdsp_cmd(7, base + 0x460, 0, 0, 0, &res);
	if (ret || res)
		return ret ?: -EIO;
	ret = cdsp_cmd(7, base + 0x410, 0x80000001, 0, 0, &res);
	if (ret || res)
		return ret ?: -EIO;
	return i == 200 ? -ETIMEDOUT : 0;
}

static int cdsp_weights(struct open_cdsp_ctx *ctx, u32 handle, u32 offset,
			u64 bytes, u32 *va, u32 *used)
{
	struct open_cdsp_buf *buf = regular_buffer(ctx, handle);
	u64 addr, base;
	u32 count, i, res, start;
	int ret;

	if (!buf || buf->is_phys)
		return -ENOENT;
	if (offset + bytes > buf->size ||
	    (buf->is_dmabuf ? buf->dmabuf_sgt->nents : buf->sgt.nents) != 1)
		return -ERANGE;
	addr = (g_cb_sids[buf->cb_idx] << 32) + buf->iova + offset;
	base = round_down(addr, SZ_16M);
	count = DIV_ROUND_UP_ULL(addr - base + bytes, SZ_16M);
	/* First search ALL 48 JTLB slots for an existing contiguous mapping so
	 * consecutive OPEN_CDSP_IOC_MATMUL calls reuse cached windows across layers. */
	for (start = 0; start + count <= ARRAY_SIZE(ctx->windows); start++) {
		for (i = 0; i < count; i++)
			if (ctx->windows[start + i] != base + (u64)i * SZ_16M)
				break;
		if (i == count) {
			if (start + count > *used)
				*used = start + count;
			goto mapped;
		}
	}
	/* Miss: for single-job matmul (*used == 0), rotate a ring cursor across
	 * all 48 slots (768 MB cache); for multi-job queues, append after *used
	 * so earlier jobs in the same submit batch keep their windows live. */
	if (*used == 0) {
		if (ctx->win_next + count > ARRAY_SIZE(ctx->windows))
			ctx->win_next = 0;
		start = ctx->win_next;
		ctx->win_next = (start + count) % ARRAY_SIZE(ctx->windows);
		*used = start + count;
	} else {
		start = *used;
		if (count > ARRAY_SIZE(ctx->windows) - start)
			return -E2BIG;
		*used += count;
	}
	for (i = start; i < start + count; i++, base += SZ_16M) {
		if (ctx->windows[i] == base)
			continue;
		ctx->windows[i] = 0;
		ret = cdsp_cmd(18, lower_32_bits(base), upper_32_bits(base),
			       BIT(31) | i, 0, &res);
		if (ret || res != 0x40000000 + i * SZ_16M)
			return ret ?: -EIO;
		ctx->windows[i] = base;
	}
mapped:
	*va = 0x40000000 + start * SZ_16M + (addr & (SZ_16M - 1));
	return 0;
}

static int cdsp_prepare(struct open_cdsp_ctx *ctx, struct open_cdsp_matmul *r,
			u32 *used, u32 fw, u32 index, u64 *bytes_out)
{
	u32 op, a = 0, b = 0, va, m = r->m, k = r->k, n = r->n;
	u64 weights, x, y;
	int ret;

	bool affine = r->flags & OPEN_CDSP_MATMUL_AFFINE;
	bool group16 = r->flags & OPEN_CDSP_MATMUL_GROUP16;
	bool pipeline = r->flags & OPEN_CDSP_MATMUL_PIPELINE;
	bool shared = r->flags & OPEN_CDSP_MATMUL_SHARED_PLANE;
	u32 mode = shared ? 4 : (group16 ? 2 : 0) | affine;

	if (pipeline && (fw < 15 || r->format != OPEN_CDSP_Q4_HMX || n != 1))
		return -EINVAL;
	if (shared && (fw < 13 || !affine || group16 || k != 512 ||
		       (r->format != OPEN_CDSP_Q4_VECTOR && r->format != OPEN_CDSP_Q4_BATCH)))
		return -EINVAL;

	if (group16 && affine && (fw < 12 || (r->format != OPEN_CDSP_Q4_VECTOR &&
					     r->format != OPEN_CDSP_Q4_BATCH)))
		return -EINVAL;

	if (group16 && (fw < 9 || (k != 256 && (k & 511)) ||
			r->format == OPEN_CDSP_Q4_HMX || r->format == OPEN_CDSP_INT8))
		return -EINVAL;
	if (r->flags & ~(OPEN_CDSP_MATMUL_AFFINE | OPEN_CDSP_MATMUL_GROUP16 |
			 OPEN_CDSP_MATMUL_SHARED_PLANE | OPEN_CDSP_MATMUL_PIPELINE |
			 OPEN_CDSP_MATMUL_Q6_U8) ||
	    (affine && (fw < 6 || (fw < 11 && r->format == OPEN_CDSP_Q8_VECTOR))) || m < 16 || m > 700000 || !k || k > 16384 ||
	    !n || n > 1024 || ((r->x_offset | r->y_offset | r->weight_offset) & 127))
		return -EINVAL;
	if (r->format == OPEN_CDSP_HMX_U8S8) {
		if (fw < 15 || r->flags || n != 1 || ((m | k) & 31))
			return -EINVAL;
		op = 32;
		x = (u64)k * 4;
		y = (u64)m * 4;
		weights = (u64)m * k;
	} else if (r->format == OPEN_CDSP_HMX_Q4_INT8) {
		bool q6_u8 = r->flags & OPEN_CDSP_MATMUL_Q6_U8;

		if (fw < 16 || (r->flags & ~(OPEN_CDSP_MATMUL_GROUP16 | OPEN_CDSP_MATMUL_Q6_U8)) ||
		    (group16 && q6_u8) ||
		    (n != 1 && ((n > 64) || q6_u8 || (group16 && n != 2))) ||
		    (m & 31) || ((group16 || q6_u8) ? (k & 31) : (k & 127)))
			return -EINVAL;
		op = 33;
		mode = (group16 ? 0x100U : 0U) |
		       (n == 2 ? 0x200U : (n > 2 ? (0x800U | (((n - 1) & 0x3FU) << 12)) : 0U)) |
		       (q6_u8 ? 0x400U : 0U);
		x = n > 2 ? (u64)(k / 32) * 2048 : (u64)n * k * 4;
		y = (u64)n * m * 4;
		weights = q6_u8   ? (u64)(m / 32) * (k / 32) * 1152
			: group16 ? (u64)(m / 32) * (k / 32) * 640
				  : (u64)(m / 32) * (k / 128) * 2176;
	} else if (r->format == OPEN_CDSP_INT8) {
		if (fw < 8 || affine || (k & 127) || n > 32)
			return -EINVAL;
		op = 30;
		b = n;
		x = (u64)n * k;
		y = (u64)n * m * 4;
		weights = (u64)m * k;
	} else if (r->format == OPEN_CDSP_Q4_HMX) {
		bool decode = n == 1 && fw >= 14;

		if (((m | k) & 31) || (!decode && (n & 31)) || k > (affine ? 10880 : 12800))
			return -EINVAL;
		op = 27;
		/* Decode transfers just the first interleaved FP16 pair. */
		a = decode ? 1 : n / 32;
		b = pipeline ? 2 : decode;
		x = (u64)(decode ? 2 : n) * k * 2;
		y = (u64)(decode ? 2 : n) * m * 2;
		if (x > SZ_4M)
			return -E2BIG;
	} else {
		u32 scales = max(k / (group16 ? 4 : 8), 128U) * (1 + affine);

		if (!group16 && (k & 1023) && !(fw >= 6 && (k == 256 || k == 512)))
			return -EINVAL;
		if (r->format == OPEN_CDSP_Q8_BATCH) {
			if (fw < 8 || (affine && fw < 11) || n < 2 || n > 32)
				return -EINVAL;
			op = 24;
			b = n;
		} else if (r->format == OPEN_CDSP_Q4_BATCH) {
			if ((n & 3) || n > 32)
				return -EINVAL;
			op = 25;
			b = n / 4;
		} else if (n == 1 && r->format <= OPEN_CDSP_Q8_VECTOR) {
			op = r->format == OPEN_CDSP_Q4_VECTOR ? 21 : 24;
		} else {
			return -EINVAL;
		}
		x = (u64)n * (k + scales);
		weights = (u64)m * ((op == 24 ? k : k / 2) + (shared ? 128 : scales));
		y = (u64)n * m * 4;
		if (x > SZ_1M)
			return -E2BIG;
	}
	if (op == 27)
		weights = (u64)m * k * (5 + affine) / 8;
	if (r->x_offset + x > CDSP_ARENA_SIZE || r->y_offset + y > CDSP_ARENA_SIZE ||
	    (r->x_offset < r->y_offset + y && r->y_offset < r->x_offset + x))
		return -ERANGE;
	if (!r->weight_handle) {
		u64 end = r->weight_offset + weights;

		if (end > CDSP_ARENA_SIZE ||
		    (r->weight_offset < r->x_offset + x && r->x_offset < end) ||
		    (r->weight_offset < r->y_offset + y && r->y_offset < end))
			return -ERANGE;
		va = CDSP_ARENA_PA + r->weight_offset;
	} else if (op == 33) {
		struct open_cdsp_buf *buf = regular_buffer(ctx, r->weight_handle);
		u64 addr, base;
		u32 count;

		if (!buf || buf->is_phys)
			return -ENOENT;
		if (r->weight_offset + weights > buf->size ||
		    (buf->is_dmabuf ? buf->dmabuf_sgt->nents : buf->sgt.nents) != 1)
			return -ERANGE;
		addr = (g_cb_sids[buf->cb_idx] << 32) + buf->iova + r->weight_offset;
		base = round_down(addr, SZ_16M);
		count = DIV_ROUND_UP_ULL(addr - base + weights, SZ_16M);
		if (count > ARRAY_SIZE(ctx->windows))
			return -E2BIG;
		/* Firmware maps slots 0..count-1 inline (~15 ns/slot); invalidate driver cache for them. */
		memset(ctx->windows, 0, count * sizeof(ctx->windows[0]));
		a = lower_32_bits(addr);
		b = upper_32_bits(addr);
		mode = count | (group16 ? 0x100U : 0U) |
		       (n == 2 ? 0x200U : (n > 2 ? (0x800U | (((n - 1) & 0x3FU) << 12)) : 0U)) |
		       ((r->flags & OPEN_CDSP_MATMUL_Q6_U8) ? 0x400U : 0U);
		va = 0;
	} else {
		ret = cdsp_weights(ctx, r->weight_handle, r->weight_offset, weights, &va, used);
		if (ret)
			return ret;
	}
	if ((op == 27 || op == 32 || (op == 33 && n > 2)) && !hmx_ready) {
		ret = cdsp_hmx_enable();
		if (ret)
			return ret;
		hmx_ready = true;
	}
	if (index < OPEN_CDSP_QUEUE_MAX) {
		void __iomem *p = mailbox + 0x800 + index * 48;

		writel_relaxed(op, p);
		writel_relaxed(a, p + 4);
		writel_relaxed(b, p + 8);
		writel_relaxed(mode, p + 12);
		writel_relaxed(va, p + 16);
		writel_relaxed(CDSP_ARENA_PA + r->x_offset, p + 20);
		writel_relaxed(CDSP_ARENA_PA + r->y_offset, p + 24);
		writel_relaxed(m, p + 28);
		writel_relaxed(k, p + 32);
		if (bytes_out)
			*bytes_out = weights;
		atomic64_add(weights, &stat_bytes);
		return 0;
	}
	writel_relaxed(va, mailbox + 0x100);
	writel_relaxed(CDSP_ARENA_PA + r->x_offset, mailbox + 0x104);
	writel_relaxed(CDSP_ARENA_PA + r->y_offset, mailbox + 0x108);
	writel_relaxed(m, mailbox + 0x10c);
	writel_relaxed(k, mailbox + 0x110);
	if (index == OPEN_CDSP_QUEUE_MAX + 1) {
		u32 target;

		ret = cdsp_cmd_start(op, a, b, mode, &target);
		if (ret)
			return ret;
		inflight_ctx = ctx;
		inflight_op = op;
		inflight_target = target;
		inflight_bytes = weights;
		inflight_start_ns = wait_cmd_start_ns;
		if (bytes_out)
			*bytes_out = weights;
		atomic64_add(weights, &stat_bytes);
		atomic64_inc(&stat_jobs);
		return 0;
	}
	{
		u64 t0 = ktime_get_ns();

		ret = cdsp_cmd(op, a, b, mode, weights, &r->result[0]);
		if (ret)
			return ret;
		atomic64_add(ktime_get_ns() - t0, &stat_busy_ns);
	}
	if (bytes_out)
		*bytes_out = weights;
	r->result[1] = readl(mailbox + 0x4c);
	r->cycles = readl(mailbox + 0x50);
	atomic64_add(weights, &stat_bytes);
	atomic64_inc(&stat_jobs);
	atomic64_add(r->cycles, &stat_cycles);
	return r->result[0] == 0xdead0001 ? -EOPNOTSUPP : 0;
}

static int cdsp_submit(struct open_cdsp_ctx *ctx, struct open_cdsp_queue *q, u32 fw, bool async)
{
	u32 used = 0, i, completed, target;
	u64 queued_bytes = 0;
	int ret;

	if (!q->count || q->count > OPEN_CDSP_QUEUE_MAX)
		return -EINVAL;
	for (i = 0; i < q->count; i++) {
		u64 jb = 0;

		ret = cdsp_prepare(ctx, &q->jobs[i], &used, fw, i, &jb);
		if (ret)
			return ret;
		queued_bytes += jb;
	}
	if (async) {
		ret = cdsp_cmd_start(28, q->count, 0, 0, &target);
		if (ret)
			return ret;
		inflight_ctx = ctx;
		inflight_op = 28;
		inflight_target = target;
		inflight_bytes = queued_bytes;
		inflight_start_ns = wait_cmd_start_ns;
		return 0;
	}
	{
		u64 t0 = ktime_get_ns();

		ret = cdsp_cmd(28, q->count, 0, 0, queued_bytes, &completed);
		if (ret || completed != q->count)
			return ret ?: -EIO;
		atomic64_add(ktime_get_ns() - t0, &stat_busy_ns);
	}
	for (i = 0; i < completed; i++) {
		void __iomem *p = mailbox + 0x800 + i * 48;

		q->jobs[i].cycles = readl(p + 36);
		q->jobs[i].result[0] = readl(p + 40);
		q->jobs[i].result[1] = readl(p + 44);
		atomic64_add(q->jobs[i].cycles, &stat_cycles);
	}
	atomic64_add(completed, &stat_jobs);
	q->completed = completed;
	return 0;
}

static int update_votes(void)
{
	struct open_cdsp_ctx *c;
	u32 avg = 0, peak = 0;
	int i, ret;

	if (mailbox_fault)
		return -EIO;
	list_for_each_entry(c, &sessions, node) {
		avg = max(avg, c->bw.avg_kbps);
		peak = max(peak, c->bw.peak_kbps);
	}
	for (i = 0; i < g_num_icc; i++) {
		ret = icc_set_bw(g_icc_paths[i], avg, peak);
		if (ret)
			return ret;
	}
	/* DVFS rule: lower Q6 PLL frequency BEFORE dropping NSP rail off TURBO_L1! */
	if (peak == 0 && cur_pll_l > 0x17 && !raw_owner &&
	    readl(mailbox + 0x68) == 0x484d5831U) {
		u32 res = 0;

		ret = cdsp_cmd(16, 0x17, 0, 0, 0, &res);
		if (mailbox_fault)
			return ret;
		if (!ret)
			cur_pll_l = 0x17;
	}
	open_cdsp_set_nsp_boost(peak != 0);
	return 0;
}

static int switch_arena(u64 pa, bool save)
{
	u32 result;
	int ret = cdsp_cmd(31, lower_32_bits(pa), upper_32_bits(pa), save, 0, &result);

	if (ret || result != CDSP_ARENA_PA)
		return ret ?: -EIO;
	active_pa = pa;
	return 0;
}

/* Return with session_lock held on success. */
static int begin_job(struct open_cdsp_ctx *ctx, u32 fw, bool *resume)
{
	int ret;

	if (!resume)
		atomic_inc(&compute_waiters);
	mutex_lock(&session_lock);
	if (!resume)
		atomic_dec(&compute_waiters);
	if (raw_owner || (fw < 10 && clients != 1) || !ctx->mapped) {
		mutex_unlock(&session_lock);
		return -EBUSY;
	}
	ret = cdsp_drain_inflight();
	if (ret)
		goto failed;
	if (owner != ctx) {
		if (active_pa != ctx->arena_pa) {
			ret = switch_arena(ctx->arena_pa, owner && owner->render_ready);
			if (ret) {
				mutex_unlock(&session_lock);
				return ret;
			}
		}
		memset(ctx->windows, 0, sizeof(ctx->windows));
		ctx->win_next = 0;
		if (resume)
			*resume = ctx->render_ready;
		owner = ctx;
	}
	{
		/* SET_BW acquires the NSP performance vote. Never raise the
		 * PLL on an unboosted rail, even for the first graph job.
		 */
		u32 target = g_nsp_pd ? READ_ONCE(q6_pll_l) : 0;

		if (readl(mailbox + 0x30) == 0 || readl(mailbox + 0x68) != 0x484d5831U) {
			hmx_ready = false;
			cur_pll_l = 0;
		}
		if (!hmx_ready && fw >= 15) {
			if (!cdsp_hmx_enable())
				hmx_ready = true;
		}
		if (mailbox_fault) {
			ret = -EIO;
			goto failed;
		}
		if (target >= 0x17 && target <= 0x49 && target != cur_pll_l) {
			u32 res = 0;

			if (!cdsp_cmd(16, target, 0, 0, 0, &res)) {
				cur_pll_l = target;
				pr_info("open_cdsp: Q6 PLL slewed to L=0x%x (%u.%u MHz, reg=0x%x)\n",
					target, (target * 192) / 10, (target * 192) % 10, res);
			}
		}
		if (mailbox_fault) {
			ret = -EIO;
			goto failed;
		}
		writel(0x484d5831U, mailbox + 0x68);
	}
	return 0;
failed:
	mutex_unlock(&session_lock);
	return ret;
}

static bool supports_multi(u32 fw)
{
	return fw >= 10 && fw <= 28;
}

static int open_cdsp_open(struct inode *inode, struct file *filp)
{
	struct open_cdsp_ctx *ctx;

	ctx = kzalloc(sizeof(*ctx), GFP_KERNEL);
	if (!ctx)
		return -ENOMEM;
	mutex_init(&ctx->lock);
	idr_init(&ctx->bufs);
	mutex_lock(&session_lock);
	if (mailbox_fault) {
		mutex_unlock(&session_lock);
		idr_destroy(&ctx->bufs);
		kfree(ctx);
		return -EIO;
	}
	if (READ_ONCE(draining) || raw_owner || (owner && !supports_multi(readl(mailbox + 4)))) {
		mutex_unlock(&session_lock);
		kfree(ctx);
		return -EBUSY;
	}
	list_add_tail(&ctx->node, &sessions);
	clients++;
	mutex_unlock(&session_lock);
	filp->private_data = ctx;
	return 0;
}

static int open_cdsp_release(struct inode *inode, struct file *filp)
{
	struct open_cdsp_ctx *ctx = filp->private_data;
	struct open_cdsp_buf *buf;
	int id, ret;

	mutex_lock(&ctx->lock);
	mutex_lock(&session_lock);
	if (cdsp_drain_inflight())
		goto preserve;
	/* Flush dirty Hexagon L2 lines (e.g. scr_va / KV-cache) BEFORE unmapping SMMU IOVAs! */
	if (!idr_is_empty(&ctx->bufs) && !raw_owner) {
		u32 inv_res = 0;

		if (readl(mailbox) != 0x43445350) {
			quarantine_mailbox(19, 0, -ENODEV);
			goto preserve;
		}

		ret = cdsp_cmd(19, 0, 0, 0, 0, &inv_res);
		/* CMD_DCACHE_INV reports success as result[0] == 1. */
		if (ret || inv_res != 1) {
			quarantine_mailbox(19, readl(mailbox + 0x30), ret ?: -EIO);
			goto preserve;
		}
	}
	if (owner == ctx) {
		if (active_pa != CDSP_ARENA_PA) {
			ret = switch_arena(CDSP_ARENA_PA, false);
			if (ret) {
				quarantine_mailbox(31, readl(mailbox + 0x30), ret);
				goto preserve;
			}
		}
		owner = NULL;
	}
	if (direct == ctx) {
		direct = NULL;
		if (!ctx->arena_cpu) {
			if (ctx->arena_is_wb) {
				if (arena_wb_users)
					arena_wb_users--;
			} else if (arena_wc_users) {
				arena_wc_users--;
			}
		}
	}
	if (raw_owner == ctx)
		raw_owner = NULL;
	list_del(&ctx->node);
	clients--;
	update_votes();
	if (ctx->arena_cpu) {
		dma_free_wc(ctx->arena_dev, ctx->arena_size, ctx->arena_cpu, ctx->arena_dma);
		banks.cb_mapped[ctx->arena_cb] -= ctx->arena_size;
	}
	idr_for_each_entry(&ctx->bufs, buf, id) {
		if (!buf->is_phys)
			banks.cb_mapped[buf->cb_idx] -= buf->size;
		open_cdsp_free_buf(buf);
	}
	idr_destroy(&ctx->bufs);
	if (!clients) {
		/* Keep hmx_ready=true across client closes (HMX stays powered until rproc stop). */
		for (id = 0; id < CDSP_MAX_CBS; id++) {
			if (banks.cb_pdev[id])
				platform_device_unregister(banks.cb_pdev[id]);
			of_node_put(banks.cb_np[id]);
		}
		memset(&banks, 0, sizeof(banks));
	}
	mutex_unlock(&session_lock);
	mutex_unlock(&ctx->lock);
	kfree(ctx);
	return 0;
preserve:
	/* Keep ctx on the session list: DMA refs, votes, arena and SMMU banks stay pinned
	 * until remoteproc is stopped and /sys/class/misc/open-cdsp/recover reclaims them.
	 */
	ctx->released = true;
	mutex_unlock(&session_lock);
	mutex_unlock(&ctx->lock);
	return 0;
}

#define CDSP_DC_LINE 64
static void cdsp_dc_range(void *base, u32 off, u32 len, bool inv)
{
	u64 start = (u64)off & ~(u64)(CDSP_DC_LINE - 1);
	u64 end = ((u64)off + len + CDSP_DC_LINE - 1) & ~(u64)(CDSP_DC_LINE - 1);

	if (!base || end > CDSP_ARENA_SIZE)
		return;
	for (; start < end; start += CDSP_DC_LINE) {
		void *p = (char *)base + start;

		if (inv)
			asm volatile("dc civac, %0" :: "r"(p) : "memory");
		else
			asm volatile("dc cvac, %0" :: "r"(p) : "memory");
	}
}

static void cdsp_dc_sync(void)
{
	asm volatile("dsb sy" ::: "memory");
}

static void cdsp_arena_flush_all(void)
{
	u32 off;

	if (!arena_wb_map)
		return;
	for (off = 0; off < CDSP_ARENA_SIZE; off += CDSP_DC_LINE) {
		void *p = (char *)arena_wb_map + off;

		asm volatile("dc civac, %0" :: "r"(p) : "memory");
	}
	cdsp_dc_sync();
}

/* The first client retains the original carveout. Additional clients use
 * private write-combined DMA pages and a 16 MiB aligned SMMU window.
 */
static int map_arena(struct open_cdsp_ctx *ctx, struct vm_area_struct *vma,
		     unsigned long len, bool wb)
{
	int ret = 0;

	mutex_lock(&session_lock);
	if (mailbox_fault) {
		ret = -EIO;
		goto done;
	}
	if (wb && direct && direct != ctx) {
		ret = -EBUSY;
		goto done;
	}
	if (!ctx->mapped) {
		if (!direct) {
			if (wb) {
				if (arena_wc_users) {
					ret = -EBUSY;
					goto done;
				}
				if (!arena_wb_map) {
					arena_wb_map = memremap(CDSP_ARENA_PA, CDSP_ARENA_SIZE,
								MEMREMAP_WB);
					if (!arena_wb_map) {
						ret = -ENOMEM;
						goto done;
					}
				}
				memset(arena_wb_map, 0, CDSP_ARENA_SIZE);
				cdsp_arena_flush_all();
				ctx->arena_is_wb = true;
				arena_wb_users++;
			} else {
				void __iomem *area;

				if (arena_wb_users) {
					ret = -EBUSY;
					goto done;
				}
				area = ioremap_wc(CDSP_ARENA_PA, CDSP_ARENA_SIZE);
				if (!area) {
					ret = -ENOMEM;
					goto done;
				}
				memset_io(area, 0, CDSP_ARENA_SIZE);
				wmb();
				iounmap(area);
				ctx->arena_is_wb = false;
				arena_wc_users++;
			}
			direct = ctx;
			ctx->arena_pa = CDSP_ARENA_PA;
		} else {
			if (wb) {
				ret = -EBUSY;
				goto done;
			}
			if (raw_owner || !supports_multi(readl(mailbox + 4))) {
				ret = -EBUSY;
				goto done;
			}
			ctx->arena_dev = open_cdsp_get_cb_dev(2 * CDSP_ARENA_SIZE, &ctx->arena_cb);
			if (!ctx->arena_dev) {
				ret = -ENODEV;
				goto done;
			}
			ctx->arena_size = CDSP_ARENA_SIZE;
			ctx->arena_cpu = dma_alloc_wc(ctx->arena_dev, ctx->arena_size,
						      &ctx->arena_dma, GFP_KERNEL | __GFP_ZERO);
			if (ctx->arena_cpu && !IS_ALIGNED(ctx->arena_dma, CDSP_ARENA_SIZE)) {
				dma_free_wc(ctx->arena_dev, ctx->arena_size, ctx->arena_cpu, ctx->arena_dma);
				ctx->arena_size *= 2;
				ctx->arena_cpu = dma_alloc_wc(ctx->arena_dev, ctx->arena_size,
							      &ctx->arena_dma, GFP_KERNEL | __GFP_ZERO);
			}
			if (!ctx->arena_cpu) {
				ret = -ENOMEM;
				goto done;
			}
			refresh_bank(ctx->arena_dev);
			banks.cb_mapped[ctx->arena_cb] += ctx->arena_size;
			ctx->arena_pa = (g_cb_sids[ctx->arena_cb] << 32) |
					ALIGN(ctx->arena_dma, CDSP_ARENA_SIZE);
		}
	}
	if (ctx->arena_cpu) {
		if (wb) {
			ret = -EBUSY;
			goto done;
		}
	} else if (ctx->arena_is_wb != wb) {
		ret = -EBUSY;
		goto done;
	}
	ctx->mapped = true;
	if (ctx->arena_cpu) {
		vma->vm_pgoff = (lower_32_bits(ctx->arena_pa) - ctx->arena_dma) >> PAGE_SHIFT;
		ret = dma_mmap_wc(ctx->arena_dev, vma, ctx->arena_cpu, ctx->arena_dma,
				  ctx->arena_size);
	} else {
		if (!wb)
			vma->vm_page_prot = pgprot_writecombine(vma->vm_page_prot);
		ret = remap_pfn_range(vma, vma->vm_start, CDSP_ARENA_PA >> PAGE_SHIFT,
				      len, vma->vm_page_prot);
	}
done:
	mutex_unlock(&session_lock);
	return ret;
}

static int open_cdsp_mmap(struct file *filp, struct vm_area_struct *vma)
{
	struct open_cdsp_ctx *ctx = filp->private_data;
	unsigned long off = vma->vm_pgoff << PAGE_SHIFT;
	unsigned long len = vma->vm_end - vma->vm_start;
	phys_addr_t pa;

	if (off == OPEN_CDSP_MMAP_MBOX_OFF && len <= CDSP_MBOX_SIZE) {
		mutex_lock(&session_lock);
		if (mailbox_fault) {
			mutex_unlock(&session_lock);
			return -EIO;
		}
		if (owner || clients != 1 || ctx->arena_cpu || active_pa != CDSP_ARENA_PA) {
			mutex_unlock(&session_lock);
			return -EBUSY;
		}
		raw_owner = ctx;
		mutex_unlock(&session_lock);
		pa = CDSP_MBOX_PA;
		vma->vm_page_prot = pgprot_noncached(vma->vm_page_prot);
	} else if (off == OPEN_CDSP_MMAP_ARENA_OFF && len <= CDSP_ARENA_SIZE) {
		return map_arena(ctx, vma, len, false);
	} else if (off == OPEN_CDSP_MMAP_ARENA_WB_OFF && len <= CDSP_ARENA_SIZE) {
		return map_arena(ctx, vma, len, true);
	} else if (off >= OPEN_CDSP_MMAP_PHYS_BASE) {
		u32 handle = (u32)((off - OPEN_CDSP_MMAP_PHYS_BASE) >> 24);
		struct open_cdsp_buf *buf;

		mutex_lock(&ctx->lock);
		buf = regular_buffer(ctx, handle);
		if (!buf || !buf->is_phys || len > buf->size) {
			mutex_unlock(&ctx->lock);
			return -EINVAL;
		}
		pa = buf->phys_addr;
		mutex_unlock(&ctx->lock);
		vma->vm_page_prot = pgprot_writecombine(vma->vm_page_prot);
	} else {
		return -EINVAL;
	}

	return remap_pfn_range(vma, vma->vm_start, pa >> PAGE_SHIFT,
			       len, vma->vm_page_prot);
}

/* Firmware 19 takes a list of weight addresses when every node uses
 * the same Q8 input and contiguous, non-aliasing FP32 output slots.
 * Buffer lookup and range checks still run in the normal graph path.
 */
static bool q40_contiguous_graph(const struct open_cdsp_graph *g)
{
	const struct open_cdsp_nn_op *first = &g->nodes[0].u.nn;
	u32 x = first->bufs[1].offset, y = first->bufs[2].offset;
	u32 i;

	if ((first->aux0 != 1 && first->aux0 != 2) ||
	    (first->aux0 == 2 && (g->count & 1)) ||
	    g->count > 16 || ((x | y) & 127) ||
	    (u64)x + 2304 > CDSP_ARENA_SIZE ||
	    (u64)y + g->count * 2048 > CDSP_ARENA_SIZE ||
	    (x + 2304 > y && y + g->count * 2048 > x))
		return false;
	for (i = 0; i < g->count; i++) {
		const struct open_cdsp_nn_op *op = &g->nodes[i].u.nn;

		if (g->nodes[i].kind != OPEN_CDSP_GRAPH_NODE_NN ||
		    op->op != OPEN_CDSP_NN_Q40_DIRECT || op->aux0 != first->aux0 ||
		    (first->aux0 == 2 && op->fparam0 != first->fparam0) ||
		    op->bufs[1].offset != x || op->bufs[2].offset != y + i * 2048)
			return false;
	}
	return true;
}

static void cdsp_graph_dc(const struct open_cdsp_graph *g, bool inv)
{
	u32 i, j;

	for (i = 0; i < g->count; i++) {
		const struct open_cdsp_graph_node *gn = &g->nodes[i];

		if (gn->kind == OPEN_CDSP_GRAPH_NODE_NN) {
			const struct open_cdsp_nn_op *op = &gn->u.nn;

			for (j = 0; j < 6; j++) {
				if (op->bufs[j].len && !op->bufs[j].handle &&
				    (u64)op->bufs[j].offset + op->bufs[j].len <= CDSP_ARENA_SIZE)
					cdsp_dc_range(arena_wb_map, op->bufs[j].offset,
						      op->bufs[j].len, inv);
			}
		} else if (gn->kind == OPEN_CDSP_GRAPH_NODE_Q4I8) {
			const struct open_cdsp_matmul *r = &gn->u.mm;

			if ((u64)r->x_offset + (u64)r->k * 4 <= CDSP_ARENA_SIZE)
				cdsp_dc_range(arena_wb_map, r->x_offset, r->k * 4, inv);
			if ((u64)r->y_offset + (u64)r->m * 4 <= CDSP_ARENA_SIZE)
				cdsp_dc_range(arena_wb_map, r->y_offset, r->m * 4, inv);
		}
	}
	cdsp_dc_sync();
}

static long open_cdsp_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
	struct open_cdsp_ctx *ctx = filp->private_data;

	if (READ_ONCE(mailbox_fault))
		return -EIO;
	switch (cmd) {
	case OPEN_CDSP_IOC_GET_CAPS: {
		struct open_cdsp_caps caps = {
			.abi = OPEN_CDSP_ABI_VERSION,
			.firmware = readl(mailbox + 4),
			.arena_bytes = CDSP_ARENA_SIZE,
			.alignment = 128,
		};

		if (readl(mailbox) != 0x43445350)
			return -ENODEV;
		if (caps.firmware >= 6 && caps.firmware <= 28)
			caps.features = OPEN_CDSP_FEATURE_SHORT_K | OPEN_CDSP_FEATURE_AFFINE |
					OPEN_CDSP_FEATURE_QUEUE;
		if (caps.firmware >= 7 && caps.firmware <= 28)
			caps.features |= OPEN_CDSP_FEATURE_RENDER;
		if (caps.firmware >= 8 && caps.firmware <= 28)
			caps.features |= OPEN_CDSP_FEATURE_HIDPI;
		if (caps.firmware >= 9 && caps.firmware <= 28)
			caps.features |= OPEN_CDSP_FEATURE_GROUP16;
		if (caps.firmware >= 11 && caps.firmware <= 28)
			caps.features |= OPEN_CDSP_FEATURE_Q8_AFFINE;
		if (caps.firmware >= 12 && caps.firmware <= 28)
			caps.features |= OPEN_CDSP_FEATURE_GROUP16_AFFINE;
		if (caps.firmware >= 13 && caps.firmware <= 28)
			caps.features |= OPEN_CDSP_FEATURE_SHARED_PLANE;
		if (caps.firmware >= 14 && caps.firmware <= 28)
			caps.features |= OPEN_CDSP_FEATURE_HMX_DECODE;
		if (caps.firmware >= 15 && caps.firmware <= 28)
			caps.features |= OPEN_CDSP_FEATURE_PIPELINE;
		if (supports_multi(caps.firmware))
			caps.features |= OPEN_CDSP_FEATURE_MULTI;
		caps.features |= OPEN_CDSP_FEATURE_DMABUF | OPEN_CDSP_FEATURE_NPUSR |
				 OPEN_CDSP_FEATURE_NN_OPS | OPEN_CDSP_FEATURE_MAILBOX_QUARANTINE;
		if (caps.firmware >= 4 && caps.firmware <= 28)
			caps.formats = caps.firmware >= 16 ? GENMASK(7, 0) :
				caps.firmware == 15 ? GENMASK(6, 0) :
				caps.firmware >= 8 ? GENMASK(5, 0) : GENMASK(3, 0);
		if (caps.firmware >= 18 && caps.firmware <= 28)
			caps.features |= OPEN_CDSP_FEATURE_Q40_TILES;
		if (caps.firmware >= 23 && caps.firmware <= 28)
			caps.features |= OPEN_CDSP_FEATURE_DENSE_PROBE | OPEN_CDSP_FEATURE_Q6_PACKED | OPEN_CDSP_FEATURE_DENSE_WIDE | OPEN_CDSP_FEATURE_HC_FUSED;
		if (caps.firmware >= 24)
			caps.features |= OPEN_CDSP_FEATURE_FSR_LITE;
		if (caps.firmware >= 26)
			caps.features |= OPEN_CDSP_FEATURE_MULTI_N | OPEN_CDSP_FEATURE_DENSE_Q40;
		if (caps.firmware >= 27 && caps.firmware <= 28)
			caps.features |= OPEN_CDSP_FEATURE_PREFILL_HMX;
		if (caps.firmware >= 22 && caps.firmware <= 28)
			caps.features |= OPEN_CDSP_FEATURE_DENSE_K;
		if (caps.firmware >= 21 && caps.firmware <= 28)
			caps.features |= OPEN_CDSP_FEATURE_MOE;
		if (caps.firmware >= 20 && caps.firmware <= 28)
			caps.features |= OPEN_CDSP_FEATURE_Q40_SWIGLU;
		if (caps.firmware >= 17 && caps.firmware <= 28)
			caps.features |= OPEN_CDSP_FEATURE_Q40_DIRECT;
		if (legacy_caps) {
			caps.features = 0;
			caps.formats = GENMASK(3, 0);
		}
		return copy_to_user((void __user *)arg, &caps, sizeof(caps)) ? -EFAULT : 0;
	}
	case OPEN_CDSP_IOC_RENDER:
	case OPEN_CDSP_IOC_SUBMIT:
	case OPEN_CDSP_IOC_SUBMIT_START:
	case OPEN_CDSP_IOC_SUBMIT_WAIT:
	case OPEN_CDSP_IOC_MATMUL:
	case OPEN_CDSP_IOC_MATMUL_START:
	case OPEN_CDSP_IOC_MATMUL_WAIT: {
		struct open_cdsp_matmul req;
		u32 used = 0, fw = readl(mailbox + 4);
		int ret;

		if (readl(mailbox) != 0x43445350 || (fw < 4 || fw > 28))
			return -ENODEV;
		if (cmd == OPEN_CDSP_IOC_RENDER) {
			struct open_cdsp_render draw;
			bool resume = false;
			ktime_t start, finish;
			s64 delay;
			u32 result;

			if (fw < 7)
				return -EOPNOTSUPP;
			if (copy_from_user(&draw, (void __user *)arg, sizeof(draw)))
				return -EFAULT;
			if (draw.flags & ~(OPEN_CDSP_FX | OPEN_CDSP_RESET |
				   (fw >= 8 ? OPEN_CDSP_HIDPI : 0)))
				return -EINVAL;
			mutex_lock(&ctx->lock);
			/* When compute is waiting, reserve one frame duration for it.
			 * Presentation time counts towards that interval.
			 */
			delay = ktime_us_delta(ctx->next_render, ktime_get());
			if (delay > 0)
				usleep_range(delay, delay + 100);
			ret = begin_job(ctx, fw, &resume);
			if (ret) {
				mutex_unlock(&ctx->lock);
				return ret;
			}
			if (!ctx->render_ready || ctx->hidpi != !!(draw.flags & OPEN_CDSP_HIDPI))
				draw.flags |= OPEN_CDSP_RESET;
			else if (resume && !(draw.flags & OPEN_CDSP_RESET))
				draw.flags |= BIT(4);
			start = ktime_get();
			ret = cdsp_cmd(29, draw.frame, draw.flags, draw.point, 0, &result);
			finish = ktime_get();
			if (atomic_read(&compute_waiters))
				ctx->next_render = ktime_add_us(finish,
					min_t(s64, 50000, ktime_us_delta(finish, start)));
			if (!ret && result != draw.frame)
				ret = -EIO;
			draw.flags &= ~BIT(4);
			ctx->hidpi = !!(draw.flags & OPEN_CDSP_HIDPI);
			ctx->render_ready = !ret;
			draw.cycles = readl(mailbox + 0x50);
			mutex_unlock(&session_lock);
			mutex_unlock(&ctx->lock);
			if (ret)
				return ret;
			return copy_to_user((void __user *)arg, &draw, sizeof(draw)) ? -EFAULT : 0;
		}
		if (cmd == OPEN_CDSP_IOC_SUBMIT || cmd == OPEN_CDSP_IOC_SUBMIT_START) {
			struct open_cdsp_queue *q;
			bool async = cmd == OPEN_CDSP_IOC_SUBMIT_START;

			if (fw < 6)
				return -EOPNOTSUPP;
			q = memdup_user((void __user *)arg, sizeof(*q));
			if (IS_ERR(q))
				return PTR_ERR(q);
			mutex_lock(&ctx->lock);
			ret = begin_job(ctx, fw, NULL);
			if (!ret) {
				ctx->render_ready = false;
				ret = cdsp_submit(ctx, q, fw, async);
				mutex_unlock(&session_lock);
			}
			mutex_unlock(&ctx->lock);
			if (!ret && !async && copy_to_user((void __user *)arg, q, sizeof(*q)))
				ret = -EFAULT;
			kfree(q);
			return ret;
		}
		if (cmd == OPEN_CDSP_IOC_SUBMIT_WAIT) {
			struct open_cdsp_queue *q;
			u32 completed = 0, i;

			q = memdup_user((void __user *)arg, sizeof(*q));
			if (IS_ERR(q))
				return PTR_ERR(q);
			mutex_lock(&ctx->lock);
			mutex_lock(&session_lock);
			if (mailbox_fault) {
				ret = -EIO;
			} else if (inflight_ctx == ctx && inflight_op == 28) {
				ret = cdsp_wait_ack(inflight_op, inflight_target, inflight_bytes, inflight_start_ns);
				if (!ret) {
					inflight_ctx = NULL;
					completed = readl(mailbox + 0x48);
					if (completed > OPEN_CDSP_QUEUE_MAX)
						completed = OPEN_CDSP_QUEUE_MAX;
					for (i = 0; i < completed; i++) {
						void __iomem *p = mailbox + 0x800 + i * 48;

						q->jobs[i].cycles = readl(p + 36);
						q->jobs[i].result[0] = readl(p + 40);
						q->jobs[i].result[1] = readl(p + 44);
					}
					q->completed = completed;
				}
			} else {
				ret = -EINVAL;
			}
			mutex_unlock(&session_lock);
			mutex_unlock(&ctx->lock);
			if (!ret && copy_to_user((void __user *)arg, q, sizeof(*q)))
				ret = -EFAULT;
			kfree(q);
			return ret;
		}
		if (cmd == OPEN_CDSP_IOC_MATMUL_WAIT) {
			if (copy_from_user(&req, (void __user *)arg, sizeof(req)))
				return -EFAULT;
			mutex_lock(&ctx->lock);
			mutex_lock(&session_lock);
			if (mailbox_fault) {
				ret = -EIO;
			} else if (inflight_ctx == ctx) {
				ret = cdsp_wait_ack(inflight_op, inflight_target, inflight_bytes, inflight_start_ns);
				if (!ret) {
					inflight_ctx = NULL;
					req.result[0] = readl(mailbox + 0x48);
					req.result[1] = readl(mailbox + 0x4c);
					req.cycles = readl(mailbox + 0x50);
					if (req.result[0] == 0xdead0001)
						ret = -EOPNOTSUPP;
				}
			} else {
				ret = -EINVAL;
			}
			mutex_unlock(&session_lock);
			mutex_unlock(&ctx->lock);
			if (ret)
				return ret;
			return copy_to_user((void __user *)arg, &req, sizeof(req)) ? -EFAULT : 0;
		}
		if (copy_from_user(&req, (void __user *)arg, sizeof(req)))
			return -EFAULT;
		mutex_lock(&ctx->lock);
		ret = begin_job(ctx, fw, NULL);
		if (!ret) {
			u32 idx = cmd == OPEN_CDSP_IOC_MATMUL_START ?
				  OPEN_CDSP_QUEUE_MAX + 1 : OPEN_CDSP_QUEUE_MAX;

			ctx->render_ready = false;
			ret = cdsp_prepare(ctx, &req, &used, fw, idx, NULL);
			mutex_unlock(&session_lock);
		}
		mutex_unlock(&ctx->lock);
		if (ret)
			return ret;
		if (cmd == OPEN_CDSP_IOC_MATMUL_START)
			return 0;
		return copy_to_user((void __user *)arg, &req, sizeof(req)) ? -EFAULT : 0;
	}
	case OPEN_CDSP_IOC_SET_BW: {
		struct open_cdsp_bw_req req;
		int ret;

		if (copy_from_user(&req, (void __user *)arg, sizeof(req)))
			return -EFAULT;
		mutex_lock(&session_lock);
		ctx->bw = req;
		ret = update_votes();
		mutex_unlock(&session_lock);
		return ret;
	}
	case OPEN_CDSP_IOC_MAP_WEIGHTS:
	case OPEN_CDSP_IOC_MAP_USER: {
		struct open_cdsp_map_req req;
		struct open_cdsp_buf *buf;
		long pinned;
		int ret, id;

		if (copy_from_user(&req, (void __user *)arg, sizeof(req)))
			return -EFAULT;
		if ((req.user_addr & ~PAGE_MASK) || (req.size & ~PAGE_MASK) || req.size == 0)
			return -EINVAL;

		buf = kzalloc(sizeof(*buf), GFP_KERNEL);
		if (!buf)
			return -ENOMEM;

		buf->weights_only = cmd == OPEN_CDSP_IOC_MAP_WEIGHTS;
		if (buf->weights_only && (req.size > (256ULL << 20) || req.flags ||
								  req.user_addr + req.size < req.user_addr)) {
			kfree(buf);
			return -EINVAL;
		}
		buf->nr_pages = req.size >> PAGE_SHIFT;
		buf->size = req.size;
		buf->pages = kvmalloc_array(buf->nr_pages, sizeof(struct page *), GFP_KERNEL);
		if (!buf->pages) {
			kfree(buf);
			return -ENOMEM;
		}

		pinned = pin_user_pages_fast(req.user_addr, buf->nr_pages,
					     (buf->weights_only ? 0 : FOLL_WRITE) | FOLL_LONGTERM, buf->pages);
		if (pinned != buf->nr_pages) {
			if (pinned > 0)
				unpin_user_pages(buf->pages, pinned);
			kvfree(buf->pages);
			kfree(buf);
			return pinned < 0 ? pinned : -EFAULT;
		}
		if (buf->weights_only) {
			atomic64_add(req.size, &stat_map_bytes);
			atomic64_add(contiguous_2m_bytes(buf->pages, buf->nr_pages), &stat_map_2m);
			atomic64_add(transparent_huge_bytes(buf->pages, buf->nr_pages), &stat_map_thp);
			atomic64_inc(&stat_map_calls);
		}

		ret = sg_alloc_table_from_pages(&buf->sgt, buf->pages, buf->nr_pages,
						0, req.size, GFP_KERNEL);
		if (ret) {
			unpin_user_pages(buf->pages, buf->nr_pages);
			kvfree(buf->pages);
			kfree(buf);
			return ret;
		}

		struct device *dma_dev;
		int cb_idx = 0;

		mutex_lock(&session_lock);
		dma_dev = open_cdsp_get_cb_dev(req.size, &cb_idx);
		if (dma_dev)
			banks.cb_mapped[cb_idx] += req.size;
		mutex_unlock(&session_lock);
		if (!dma_dev) {
			sg_free_table(&buf->sgt);
			unpin_user_pages(buf->pages, buf->nr_pages);
			kvfree(buf->pages);
			kfree(buf);
			return -ENODEV;
		}
		buf->cb_idx = cb_idx;
		buf->dma_dev = dma_dev;

		ret = dma_map_sgtable(dma_dev, &buf->sgt, buf->weights_only ? DMA_TO_DEVICE : DMA_BIDIRECTIONAL, 0);
		if (ret) {
			mutex_lock(&session_lock);
			banks.cb_mapped[cb_idx] -= req.size;
			mutex_unlock(&session_lock);
			sg_free_table(&buf->sgt);
			unpin_user_pages(buf->pages, buf->nr_pages);
			kvfree(buf->pages);
			kfree(buf);
			return ret;
		}

		/* SMMU maps the entire sg_table into one contiguous IOVA range. */
		if (buf->weights_only)
			atomic64_add(buf->sgt.nents, &stat_map_nents);
		if (buf->sgt.nents != 1) {
			dev_warn(dma_dev, "open_cdsp: non-contiguous DMA mapping (nents=%u)\n",
				 buf->sgt.nents);
		}
		refresh_bank(dma_dev);
		buf->iova = sg_dma_address(buf->sgt.sgl);

		mutex_lock(&ctx->lock);
		id = idr_alloc(&ctx->bufs, buf, 1, 0, GFP_KERNEL);
		mutex_unlock(&ctx->lock);
		if (id < 0) {
			mutex_lock(&session_lock);
			banks.cb_mapped[cb_idx] -= req.size;
			mutex_unlock(&session_lock);
			open_cdsp_free_buf(buf);
			return id;
		}

		/* Full 36-bit CDSP PA: PA[35:32] = SID (g_cb_sids[cb_idx]), PA[31:0] = IOVA */
		req.iova = (g_cb_sids[cb_idx] << 32) | (u64)buf->iova;
		req.handle = (u32)id;
		if (copy_to_user((void __user *)arg, &req, sizeof(req))) {
			mutex_lock(&ctx->lock);
			buf = idr_remove(&ctx->bufs, id);
			mutex_unlock(&ctx->lock);
			if (buf && !buf->is_phys) {
				mutex_lock(&session_lock);
				banks.cb_mapped[buf->cb_idx] -= buf->size;
				mutex_unlock(&session_lock);
			}
			open_cdsp_free_buf(buf);
			return -EFAULT;
		}
		return 0;
	}
	case OPEN_CDSP_IOC_UNMAP: {
		__u32 handle;
		struct open_cdsp_buf *buf;

		if (copy_from_user(&handle, (void __user *)arg, sizeof(handle)))
			return -EFAULT;
		mutex_lock(&ctx->lock);
		mutex_lock(&session_lock);
		if (mailbox_fault || inflight_ctx == ctx) {
			int err = mailbox_fault ? -EIO : -EBUSY;

			mutex_unlock(&session_lock);
			mutex_unlock(&ctx->lock);
			return err;
		}
		buf = idr_remove(&ctx->bufs, handle);
		if (buf && !buf->is_phys)
			banks.cb_mapped[buf->cb_idx] -= buf->size;
		mutex_unlock(&session_lock);
		mutex_unlock(&ctx->lock);
		if (!buf)
			return -ENOENT;
		open_cdsp_free_buf(buf);
		return 0;
	}
	case OPEN_CDSP_IOC_SYNC_BUF: {
		struct open_cdsp_sync_req req;
		struct open_cdsp_buf *buf;

		if (copy_from_user(&req, (void __user *)arg, sizeof(req)))
			return -EFAULT;
		mutex_lock(&ctx->lock);
		buf = regular_buffer(ctx, req.handle);
		if (buf) {
			struct device *d = buf->dma_dev ? buf->dma_dev : g_cdsp_dev;
			struct sg_table *sgt = buf->is_dmabuf ? buf->dmabuf_sgt : &buf->sgt;

			if (req.dir == OPEN_CDSP_SYNC_FOR_DEVICE)
				dma_sync_sgtable_for_device(d, sgt, DMA_BIDIRECTIONAL);
			else
				dma_sync_sgtable_for_cpu(d, sgt, DMA_BIDIRECTIONAL);
		}
		mutex_unlock(&ctx->lock);
		return buf ? 0 : -ENOENT;
	}
	case OPEN_CDSP_IOC_MAP_DMABUF: {
		struct open_cdsp_dmabuf_req req;
		struct open_cdsp_buf *buf;
		struct dma_buf *dmabuf;
		struct dma_buf_attachment *attach;
		struct sg_table *sgt;
		struct device *dma_dev;
		int cb_idx = 0, id;

		if (copy_from_user(&req, (void __user *)arg, sizeof(req)))
			return -EFAULT;
		if (req.flags)
			return -EINVAL;
		dmabuf = dma_buf_get(req.fd);
		if (IS_ERR(dmabuf))
			return PTR_ERR(dmabuf);
		if (!dmabuf->size) {
			dma_buf_put(dmabuf);
			return -EINVAL;
		}
		buf = kzalloc(sizeof(*buf), GFP_KERNEL);
		if (!buf) {
			dma_buf_put(dmabuf);
			return -ENOMEM;
		}
		mutex_lock(&session_lock);
		dma_dev = open_cdsp_get_cb_dev(dmabuf->size, &cb_idx);
		if (dma_dev)
			banks.cb_mapped[cb_idx] += dmabuf->size;
		mutex_unlock(&session_lock);
		if (!dma_dev) {
			kfree(buf);
			dma_buf_put(dmabuf);
			return -ENODEV;
		}
		attach = dma_buf_attach(dmabuf, dma_dev);
		if (IS_ERR(attach)) {
			mutex_lock(&session_lock);
			banks.cb_mapped[cb_idx] -= dmabuf->size;
			mutex_unlock(&session_lock);
			kfree(buf);
			dma_buf_put(dmabuf);
			return PTR_ERR(attach);
		}
		sgt = dma_buf_map_attachment_unlocked(attach, DMA_BIDIRECTIONAL);
		if (IS_ERR(sgt)) {
			dma_buf_detach(dmabuf, attach);
			mutex_lock(&session_lock);
			banks.cb_mapped[cb_idx] -= dmabuf->size;
			mutex_unlock(&session_lock);
			kfree(buf);
			dma_buf_put(dmabuf);
			return PTR_ERR(sgt);
		}
		if (sgt->nents != 1)
			dev_warn(dma_dev, "open_cdsp: non-contiguous dmabuf mapping (nents=%u)\n",
				 sgt->nents);
		refresh_bank(dma_dev);
		buf->is_dmabuf = true;
		buf->cb_idx = cb_idx;
		buf->dma_dev = dma_dev;
		buf->dmabuf = dmabuf;
		buf->attach = attach;
		buf->dmabuf_sgt = sgt;
		buf->size = dmabuf->size;
		buf->iova = sg_dma_address(sgt->sgl);

		mutex_lock(&ctx->lock);
		id = idr_alloc(&ctx->bufs, buf, 1, 0, GFP_KERNEL);
		mutex_unlock(&ctx->lock);
		if (id < 0) {
			mutex_lock(&session_lock);
			banks.cb_mapped[cb_idx] -= dmabuf->size;
			mutex_unlock(&session_lock);
			open_cdsp_free_buf(buf);
			return id;
		}
		req.size = buf->size;
		req.iova = (g_cb_sids[cb_idx] << 32) | (u64)buf->iova;
		req.handle = (u32)id;
		if (copy_to_user((void __user *)arg, &req, sizeof(req))) {
			mutex_lock(&ctx->lock);
			buf = idr_remove(&ctx->bufs, id);
			mutex_unlock(&ctx->lock);
			if (buf) {
				mutex_lock(&session_lock);
				banks.cb_mapped[buf->cb_idx] -= buf->size;
				mutex_unlock(&session_lock);
				open_cdsp_free_buf(buf);
			}
			return -EFAULT;
		}
		return 0;
	}
	case OPEN_CDSP_IOC_NPUSR: {
		struct open_cdsp_npusr_req *req;
		struct open_cdsp_buf *b_in, *b_w, *b_out;
		u64 pa_in, pa_w, pa_out, t0;
		u32 fw = readl(mailbox + 4), res = 0;
		int ret, i;

		if (readl(mailbox) != 0x43445350 || fw < 16)
			return -EOPNOTSUPP;
		req = memdup_user((void __user *)arg, sizeof(*req));
		if (IS_ERR(req))
			return PTR_ERR(req);
		if (!req->n_layers || req->n_layers > 16 || !req->w2 || !req->h2) {
			kfree(req);
			return -EINVAL;
		}
		mutex_lock(&ctx->lock);
		b_in = regular_buffer(ctx, req->input_handle);
		b_w = regular_buffer(ctx, req->weights_handle);
		b_out = regular_buffer(ctx, req->output_handle);
		if (!b_in || !b_w || !b_out || b_in->is_phys || b_w->is_phys || b_out->is_phys ||
		    req->input_len > b_in->size || req->weights_len > b_w->size ||
		    req->output_len > b_out->size ||
		    (b_in->is_dmabuf ? b_in->dmabuf_sgt->nents : b_in->sgt.nents) != 1 ||
		    (b_w->is_dmabuf ? b_w->dmabuf_sgt->nents : b_w->sgt.nents) != 1 ||
		    (b_out->is_dmabuf ? b_out->dmabuf_sgt->nents : b_out->sgt.nents) != 1) {
			mutex_unlock(&ctx->lock);
			kfree(req);
			return -EINVAL;
		}
		pa_in = (g_cb_sids[b_in->cb_idx] << 32) | (u64)b_in->iova;
		pa_w = (g_cb_sids[b_w->cb_idx] << 32) | (u64)b_w->iova;
		pa_out = (g_cb_sids[b_out->cb_idx] << 32) | (u64)b_out->iova;
		ret = begin_job(ctx, fw, NULL);
		if (!ret) {
			void __iomem *m = mailbox + 0x100;

			memset(ctx->windows, 0, sizeof(ctx->windows));
			writel_relaxed(lower_32_bits(pa_in), m + 0);
			writel_relaxed(upper_32_bits(pa_in), m + 4);
			writel_relaxed(req->input_len, m + 8);
			writel_relaxed(lower_32_bits(pa_w), m + 12);
			writel_relaxed(upper_32_bits(pa_w), m + 16);
			writel_relaxed(req->weights_len, m + 20);
			writel_relaxed(lower_32_bits(pa_out), m + 24);
			writel_relaxed(upper_32_bits(pa_out), m + 28);
			writel_relaxed(req->output_len, m + 32);
			writel_relaxed(req->w2, m + 36);
			writel_relaxed(req->h2, m + 40);
			writel_relaxed(req->n_layers, m + 44);
			writel_relaxed(req->iters ? req->iters : 1, m + 48);
			for (i = 0; i < 16; i++) {
				writel_relaxed(req->cb_in[i], m + 52 + i * 4);
				writel_relaxed(req->cb_out[i], m + 116 + i * 4);
			}
			t0 = ktime_get_ns();
			ret = cdsp_cmd(34, 0, 0, 0, 0, &res);
			if (!ret) {
				atomic64_add(ktime_get_ns() - t0, &stat_busy_ns);
				atomic64_add((u64)req->input_len + req->weights_len + req->output_len, &stat_bytes);
				atomic64_inc(&stat_jobs);
				atomic64_add(readl(mailbox + 0x50), &stat_cycles);
				req->usecs = readq(mailbox + 0x500);
				for (i = 0; i < 4; i++)
					req->phases[i] = readq(mailbox + 0x508 + i * 8);
				if (res)
					ret = -EIO;
			}
			mutex_unlock(&session_lock);
		}
		mutex_unlock(&ctx->lock);
		if (!ret && copy_to_user((void __user *)arg, req, sizeof(*req)))
			ret = -EFAULT;
		kfree(req);
		return ret;
	}
	case OPEN_CDSP_IOC_NPUMF: {
		struct open_cdsp_npumf_req *req;
		struct open_cdsp_buf *b_in, *b_w, *b_out, *b_scr;
		u64 pa_in, pa_w, pa_out, pa_scr, t0;
		u32 fw = readl(mailbox + 4), res = 0;
		int ret, i;

		if (readl(mailbox) != 0x43445350 || fw < 16)
			return -EOPNOTSUPP;
		req = memdup_user((void __user *)arg, sizeof(*req));
		if (IS_ERR(req))
			return PTR_ERR(req);
		mutex_lock(&ctx->lock);
		b_in = regular_buffer(ctx, req->input_handle);
		b_w = regular_buffer(ctx, req->weights_handle);
		b_out = regular_buffer(ctx, req->output_handle);
		b_scr = regular_buffer(ctx, req->scratch_handle);
		if (!b_in || !b_w || !b_out || !b_scr ||
		    b_in->is_phys || b_w->is_phys || b_out->is_phys || b_scr->is_phys ||
		    req->input_len > b_in->size || req->weights_len > b_w->size ||
		    req->output_len > b_out->size || req->scratch_len > b_scr->size ||
		    (b_in->is_dmabuf ? b_in->dmabuf_sgt->nents : b_in->sgt.nents) != 1 ||
		    (b_w->is_dmabuf ? b_w->dmabuf_sgt->nents : b_w->sgt.nents) != 1 ||
		    (b_out->is_dmabuf ? b_out->dmabuf_sgt->nents : b_out->sgt.nents) != 1 ||
		    (b_scr->is_dmabuf ? b_scr->dmabuf_sgt->nents : b_scr->sgt.nents) != 1) {
			mutex_unlock(&ctx->lock);
			kfree(req);
			return -EINVAL;
		}
		pa_in = (g_cb_sids[b_in->cb_idx] << 32) | (u64)b_in->iova;
		pa_w = (g_cb_sids[b_w->cb_idx] << 32) | (u64)b_w->iova;
		pa_out = (g_cb_sids[b_out->cb_idx] << 32) | (u64)b_out->iova;
		pa_scr = (g_cb_sids[b_scr->cb_idx] << 32) | (u64)b_scr->iova;
		ret = begin_job(ctx, fw, NULL);
		if (!ret) {
			void __iomem *m = mailbox + 0x100;

			memset(ctx->windows, 0, sizeof(ctx->windows));
			writel_relaxed(lower_32_bits(pa_in), m + 0);
			writel_relaxed(upper_32_bits(pa_in), m + 4);
			writel_relaxed(req->input_len, m + 8);
			writel_relaxed(lower_32_bits(pa_w), m + 12);
			writel_relaxed(upper_32_bits(pa_w), m + 16);
			writel_relaxed(req->weights_len, m + 20);
			writel_relaxed(lower_32_bits(pa_out), m + 24);
			writel_relaxed(upper_32_bits(pa_out), m + 28);
			writel_relaxed(req->output_len, m + 32);
			writel_relaxed(lower_32_bits(pa_scr), m + 36);
			writel_relaxed(upper_32_bits(pa_scr), m + 40);
			writel_relaxed(req->scratch_len, m + 44);
			writel_relaxed(req->flags, m + 48);
			for (i = 0; i < 128; i++)
				writel_relaxed((u32)req->stages[i], m + 52 + i * 4);
			t0 = ktime_get_ns();
			ret = cdsp_cmd(35, 0, 0, 0, 0, &res);
			if (!ret) {
				atomic64_add(ktime_get_ns() - t0, &stat_busy_ns);
				atomic64_add((u64)req->input_len + req->weights_len + req->output_len, &stat_bytes);
				atomic64_inc(&stat_jobs);
				atomic64_add(readl(mailbox + 0x50), &stat_cycles);
				req->usecs = readq(mailbox + 0x500);
				for (i = 0; i < 8; i++)
					req->phases[i] = readq(mailbox + 0x508 + i * 8);
				if (res)
					ret = -EIO;
			}
			mutex_unlock(&session_lock);
		}
		mutex_unlock(&ctx->lock);
		if (!ret && copy_to_user((void __user *)arg, req, sizeof(*req)))
			ret = -EFAULT;
		kfree(req);
		return ret;
	}
	case OPEN_CDSP_IOC_FSR: {
		struct open_cdsp_fsr_req *req;
		struct open_cdsp_buf *b_in, *b_w, *b_out, *b_scr;
		u64 pa_in, pa_w, pa_out, pa_scr, t0;
		u32 fw = readl(mailbox + 4), res = 0;
		int ret, i;

		if (readl(mailbox) != 0x43445350 || fw < 24)
			return -EOPNOTSUPP;
		req = memdup_user((void __user *)arg, sizeof(*req));
		if (IS_ERR(req))
			return PTR_ERR(req);
		mutex_lock(&ctx->lock);
		b_in = regular_buffer(ctx, req->input_handle);
		b_w = regular_buffer(ctx, req->weights_handle);
		b_out = regular_buffer(ctx, req->output_handle);
		b_scr = regular_buffer(ctx, req->scratch_handle);
		if (!b_in || !b_w || !b_out || !b_scr ||
		    b_in->is_phys || b_w->is_phys || b_out->is_phys || b_scr->is_phys ||
		    req->input_len > b_in->size || req->weights_len > b_w->size ||
		    req->output_len > b_out->size || req->scratch_len > b_scr->size ||
		    (b_in->is_dmabuf ? b_in->dmabuf_sgt->nents : b_in->sgt.nents) != 1 ||
		    (b_w->is_dmabuf ? b_w->dmabuf_sgt->nents : b_w->sgt.nents) != 1 ||
		    (b_out->is_dmabuf ? b_out->dmabuf_sgt->nents : b_out->sgt.nents) != 1 ||
		    (b_scr->is_dmabuf ? b_scr->dmabuf_sgt->nents : b_scr->sgt.nents) != 1) {
			mutex_unlock(&ctx->lock);
			kfree(req);
			return -EINVAL;
		}
		pa_in = (g_cb_sids[b_in->cb_idx] << 32) | (u64)b_in->iova;
		pa_w = (g_cb_sids[b_w->cb_idx] << 32) | (u64)b_w->iova;
		pa_out = (g_cb_sids[b_out->cb_idx] << 32) | (u64)b_out->iova;
		pa_scr = (g_cb_sids[b_scr->cb_idx] << 32) | (u64)b_scr->iova;
		ret = begin_job(ctx, fw, NULL);
		if (!ret) {
			void __iomem *m = mailbox + 0x100;

			memset(ctx->windows, 0, sizeof(ctx->windows));
			writel_relaxed(lower_32_bits(pa_in), m + 0);
			writel_relaxed(upper_32_bits(pa_in), m + 4);
			writel_relaxed(req->input_len, m + 8);
			writel_relaxed(lower_32_bits(pa_w), m + 12);
			writel_relaxed(upper_32_bits(pa_w), m + 16);
			writel_relaxed(req->weights_len, m + 20);
			writel_relaxed(lower_32_bits(pa_out), m + 24);
			writel_relaxed(upper_32_bits(pa_out), m + 28);
			writel_relaxed(req->output_len, m + 32);
			writel_relaxed(lower_32_bits(pa_scr), m + 36);
			writel_relaxed(upper_32_bits(pa_scr), m + 40);
			writel_relaxed(req->scratch_len, m + 44);
			writel_relaxed(req->flags, m + 48);
			t0 = ktime_get_ns();
			ret = cdsp_cmd(40, 0, 0, 0, 0, &res);
			if (!ret) {
				atomic64_add(ktime_get_ns() - t0, &stat_busy_ns);
				atomic64_add((u64)req->input_len + req->weights_len + req->output_len, &stat_bytes);
				atomic64_inc(&stat_jobs);
				atomic64_add(readl(mailbox + 0x50), &stat_cycles);
				req->usecs = readq(mailbox + 0x500);
				for (i = 0; i < 8; i++)
					req->phases[i] = readq(mailbox + 0x508 + i * 8);
				if (res)
					ret = -EIO;
			}
			mutex_unlock(&session_lock);
		}
		mutex_unlock(&ctx->lock);
		if (!ret && copy_to_user((void __user *)arg, req, sizeof(*req)))
			ret = -EFAULT;
		kfree(req);
		return ret;
	}
	case OPEN_CDSP_IOC_NN_OP: {
		struct open_cdsp_nn_op req;
		u32 fw = readl(mailbox + 4), res = 0;
		u32 b_lo[6] = {0}, b_hi[6] = {0}, b_len[6] = {0};
		u64 t0;
		int ret, i;

		if (readl(mailbox) != 0x43445350 || fw < 16)
			return -EOPNOTSUPP;
		if (copy_from_user(&req, (void __user *)arg, sizeof(req)))
			return -EFAULT;
		if (req.op > OPEN_CDSP_NN_PAINT || !req.n)
			return -EINVAL;
		mutex_lock(&ctx->lock);
		for (i = 0; i < 6; i++) {
			u32 len = req.bufs[i].len;

			if (!len)
				continue;
			if (!req.bufs[i].handle) {
				if ((u64)req.bufs[i].offset + len > CDSP_ARENA_SIZE) {
					mutex_unlock(&ctx->lock);
					return -ERANGE;
				}
				b_lo[i] = (u32)(CDSP_ARENA_PA + req.bufs[i].offset);
				b_hi[i] = 0xFFFFFFFFU; /* sentinel: arena VA */
				b_len[i] = len;
			} else {
				struct open_cdsp_buf *b = regular_buffer(ctx, req.bufs[i].handle);
				u64 pa;

				if (!b || b->is_phys || (u64)req.bufs[i].offset + len > b->size ||
				    (b->is_dmabuf ? b->dmabuf_sgt->nents : b->sgt.nents) != 1) {
					mutex_unlock(&ctx->lock);
					return -EINVAL;
				}
				pa = ((g_cb_sids[b->cb_idx] << 32) | (u64)b->iova) + req.bufs[i].offset;
				b_lo[i] = lower_32_bits(pa);
				b_hi[i] = upper_32_bits(pa);
				b_len[i] = len;
			}
		}
		ret = begin_job(ctx, fw, NULL);
		if (!ret) {
			void __iomem *m = mailbox + 0x100;

			memset(ctx->windows, 0, sizeof(ctx->windows));
			writel_relaxed(req.op, m + 0);
			writel_relaxed(req.n, m + 4);
			writel_relaxed(req.count, m + 8);
			writel_relaxed(req.aux0, m + 12);
			writel_relaxed(req.aux1, m + 16);
			writel_relaxed(req.aux2, m + 20);
			writel_relaxed(req.fparam0, m + 24);
			writel_relaxed(req.fparam1, m + 28);
			for (i = 0; i < 6; i++) {
				writel_relaxed(b_lo[i], m + 32 + i * 12);
				writel_relaxed(b_hi[i], m + 36 + i * 12);
				writel_relaxed(b_len[i], m + 40 + i * 12);
			}
			t0 = ktime_get_ns();
			ret = cdsp_cmd(36, 0, 0, 0, 0, &res);
			if (!ret) {
				req.cycles = readl(mailbox + 0x50);
				atomic64_add(ktime_get_ns() - t0, &stat_busy_ns);
				atomic64_inc(&stat_jobs);
				atomic64_add(req.cycles, &stat_cycles);
				if (res)
					ret = -EOPNOTSUPP;
			}
			mutex_unlock(&session_lock);
		}
		mutex_unlock(&ctx->lock);
		if (!ret && copy_to_user((void __user *)arg, &req, sizeof(req)))
			ret = -EFAULT;
		return ret;
	}
	case OPEN_CDSP_IOC_MOE: {
		static const u32 sizes[] = {144 << 20, 144 << 20, 148 << 20, 8 << 20};
		struct open_cdsp_moe m;
		u32 result = 0, fw = readl(mailbox + 4);
		u64 start;
		int i, ret;

		if ((fw < 21 || fw > 28) || readl(mailbox) != 0x43445350)
			return -EOPNOTSUPP;
		if (copy_from_user(&m, (void __user *)arg, sizeof(m)))
			return -EFAULT;
		u32 max_flags = fw >= 28 ? 1023u : fw >= 27 ? 63u : fw >= 26 ? 7u : fw >= 25 ? 3u : 1u;
		u32 nrows = fw >= 28 ? (((m.shared_q6 >> 1) & 511u) + 1u) :
			    fw >= 27 ? (((m.shared_q6 >> 1) & 31u) + 1u) :
				       (((m.shared_q6 >> 1) & 3u) + 1u);
		u32 io_bytes = 8192u * nrows;
		if (m.shared_q6 > max_flags || ((m.input | m.output) & 127) ||
		    m.input > CDSP_ARENA_SIZE - io_bytes || m.output > CDSP_ARENA_SIZE - io_bytes)
			return -EINVAL;
		mutex_lock(&ctx->lock);
		ret = begin_job(ctx, fw, NULL);
		if (!ret) {
			for (i = 0; i < 4; i++) {
				struct open_cdsp_buf *b = idr_find(&ctx->bufs, m.weights[i]);
				u64 addr;

				if (!b || !b->weights_only || b->is_phys || b->is_dmabuf ||
				    b->size != sizes[i] || b->sgt.nents != 1) {
					ret = -EINVAL;
					break;
				}
				addr = (g_cb_sids[b->cb_idx] << 32) | (u64)b->iova;
				writel_relaxed(lower_32_bits(addr), mailbox + 0x800 + i*8);
				writel_relaxed(upper_32_bits(addr), mailbox + 0x804 + i*8);
			}
			if (!ret) {
				writel_relaxed(m.limit, mailbox + 0x820);
				if (ctx->arena_is_wb) {
					cdsp_dc_range(arena_wb_map, m.input, io_bytes, false);
					cdsp_dc_sync();
				}
				start = ktime_get_ns();
				{
					u64 moe_bytes = 8ULL*(2*589824+606208) + 2*606208 +
							2097152 + 8192 +
							((m.shared_q6 & 1) ? 1310720 : 606208);
					ret = cdsp_cmd(39, CDSP_ARENA_PA + m.input, CDSP_ARENA_PA + m.output,
						       m.shared_q6, moe_bytes, &result);
				}
				if (ctx->arena_is_wb) {
					cdsp_dc_range(arena_wb_map, m.output, io_bytes, true);
					cdsp_dc_sync();
				}
				if (!ret && result != 8)
					ret = -EIO;
				if (!ret) {
					m.cycles = readl(mailbox + 0x50);
					for (i = 0; i < 8; ++i)
						m.experts[i] = readl(mailbox + 0x840 + i*4);
					m.uniq = readl(mailbox + 0x860);
					atomic64_add(ktime_get_ns()-start, &stat_busy_ns);
					atomic64_inc(&stat_jobs);
					atomic64_add(m.cycles, &stat_cycles);
					atomic64_add(8ULL*(2*589824+606208) + 2*606208 +
						     2097152 + 8192 + ((m.shared_q6 & 1) ? 1310720 : 606208), &stat_bytes);
				}
			}
			mutex_unlock(&session_lock);
		}
		mutex_unlock(&ctx->lock);
		if (!ret && copy_to_user((void __user *)arg, &m, sizeof(m)))
			ret = -EFAULT;
		return ret;
	}
	case OPEN_CDSP_IOC_NN_GRAPH: {
		struct open_cdsp_graph *g;
		bool compact;
		u32 fw = readl(mailbox + 4), completed = 0;
		u64 t0, total_bytes = 0;
		int ret = 0, i, j;

		if (readl(mailbox) != 0x43445350 || fw < 16)
			return -EOPNOTSUPP;
		g = memdup_user((void __user *)arg, sizeof(*g));
		if (IS_ERR(g))
			return PTR_ERR(g);
		if (!g->count || g->count > OPEN_CDSP_GRAPH_MAX) {
			kfree(g);
			return -EINVAL;
		}
		compact = (fw >= 19 && fw <= 28) && q40_contiguous_graph(g);
		mutex_lock(&ctx->lock);
		ret = begin_job(ctx, fw, NULL);
		if (!ret) {
			memset(ctx->windows, 0, sizeof(ctx->windows));
			for (i = 0; i < (int)g->count; i++) {
				void __iomem *node = mailbox + 0x800 + i * 112;
				struct open_cdsp_graph_node *gn = &g->nodes[i];

				if (gn->kind == OPEN_CDSP_GRAPH_NODE_NN) {
					struct open_cdsp_nn_op *op = &gn->u.nn;

					bool direct = op->op == OPEN_CDSP_NN_Q40_DIRECT;
					bool dense = op->op == OPEN_CDSP_NN_DENSE_K;
					bool hc = op->op == OPEN_CDSP_NN_HC_FUSED;
					bool dense_hmx = op->op == OPEN_CDSP_NN_DENSE_HMX;
					bool hc_hmx = op->op == OPEN_CDSP_NN_HC_HMX;

					if (hc) {
						u32 di_vec = (op->aux0 & 1) ? 53 : 37;
						u32 up_vec = (op->aux0 & 2) ? 53 : 37;
						bool super = op->aux0 & 4;
						u32 nrows = ((op->aux0 >> 3) & 3u) + 1u;
						u32 aux_max = fw >= 26 ? 31u : fw >= 25 ? 15u : 7u;
						u32 x_len = nrows * 8192u * 4u;
						u32 y_small = nrows * (super ? 2048u : 8192u) * 4u;
						u32 y_big = nrows * 8192u * 4u;
						u32 di_len = 288u * 32u * di_vec * 4u +
							(super ? 8192u * 4u + 128u : 0u);

						if (!(fw >= 23 && fw <= 28) || op->n != 8192 || op->count != 256 ||
						    op->aux0 > aux_max || op->aux2 ||
						    (nrows > 2 && fw < 26) || (nrows > 1 && nrows < 2) ||
						    (op->aux1 != 7 && op->aux1 != 10) ||
						    !op->bufs[0].handle || op->bufs[0].offset % 128 ||
						    op->bufs[0].len != di_len ||
						    !op->bufs[1].handle || op->bufs[1].offset % 128 ||
						    op->bufs[1].len != 8192u * up_vec * 4u ||
						    op->bufs[2].handle || op->bufs[2].len != x_len ||
						    op->bufs[3].handle ||
						    (op->bufs[3].len != y_small && op->bufs[3].len != y_big) ||
						    op->bufs[4].handle ||
						    (op->bufs[4].len != 128u &&
						     !(nrows == 1 && super &&
						       op->bufs[4].len == 128u + 8192u * 4u + 1024u)) ||
						    (op->bufs[2].offset | op->bufs[3].offset |
						     op->bufs[4].offset) % 128 ||
						    op->bufs[5].handle || op->bufs[5].len ||
						    op->bufs[5].offset) {
							ret = -EINVAL;
							break;
						}
					}
					if (dense) {
						u32 base = op->aux0 & 31u;
						u32 nrows = ((op->aux0 >> 5) & 3u) + 1u;
						u32 aux_max = fw >= 26 ? 127u : fw >= 25 ? 48u : 16u;
						u32 vectors = base == 16 ? 512 : base == 17 ? 36 :
							base & 8 ? 53 : base & 1 ? 69 : 37;

						if ((fw < 22 || fw > 28) ||
						    (fw == 22 && (op->count != 2048 || op->n % 512 || op->aux0 > 1)) ||
						    (nrows > 2 && fw < 26) ||
						    op->aux0 > aux_max ||
						    !(base <= 16 || (base == 17 && fw >= 26)) ||
						    (base & 9) == 8 ||
						    (base == 17 && (nrows != 1 || op->n % 512 ||
						                    op->count != 2048)) ||
						    (base == 16 && (op->n != 128 || op->count != 2048 || nrows != 1)) ||
						    !op->count || op->count > 8192 || op->count % 256 ||
						    op->n > 16384 || op->n % 32 ||
						    !op->bufs[0].handle || op->bufs[0].offset % 128 ||
						    op->bufs[0].len != op->n * (op->count / 256) * vectors * 4 ||
						    op->bufs[1].handle || op->bufs[1].len != op->count * 4 * nrows ||
						    op->bufs[2].handle || op->bufs[2].len != op->n * 4 * nrows ||
						    (op->bufs[1].offset | op->bufs[2].offset) % 128) {
							ret = -EINVAL;
							break;
						}
					}
					if (dense_hmx) {
						u32 base = op->aux0 & 31u;
						u32 nrows = ((op->aux0 >> 5) & 255u) + 1u;
						u32 vectors = base == 9 ? 53 : 37;

						if ((fw < 27 || fw > 28) || (base != 0 && base != 9) ||
						    op->aux0 > 8191u ||
						    op->aux0 != (base | ((nrows - 1u) << 5)) ||
						    op->n < 32 || op->n > 16384 || op->n % 32 ||
						    op->count < 256 || op->count > 8192 || op->count % 256 ||
						    !op->bufs[0].handle || op->bufs[0].offset % 128 ||
						    op->bufs[0].len != op->n * (op->count / 256) * vectors * 4 ||
						    op->bufs[1].handle || op->bufs[1].len != op->count * 4 * nrows ||
						    op->bufs[2].handle || op->bufs[2].len != op->n * 4 * nrows ||
						    (op->bufs[1].offset | op->bufs[2].offset) % 128 ||
						    op->bufs[3].len || op->bufs[4].len || op->bufs[5].len) {
							ret = -EINVAL;
							break;
						}
					}
					if (hc_hmx) {
						u32 base = op->aux0 & 7u;
						u32 di_vec = (op->aux0 & 1) ? 53 : 37;
						u32 up_vec = (op->aux0 & 2) ? 53 : 37;
						bool super = op->aux0 & 4;
						u32 nrows = ((op->aux0 >> 3) & 255u) + 1u;
						u32 x_len = nrows * 8192u * 4u;
						u32 y_len = nrows * (super ? 2048u : 8192u) * 4u;
						u32 di_len = 288u * 32u * di_vec * 4u +
							(super ? 8192u * 4u + 128u : 0u);

						if ((fw < 27 || fw > 28) || op->n != 8192 || op->count != 256 ||
						    op->aux0 > 2047u ||
						    op->aux0 != (base | ((nrows - 1u) << 3)) || op->aux2 ||
						    (op->aux1 != 7 && op->aux1 != 10) ||
						    !op->bufs[0].handle || op->bufs[0].offset % 128 ||
						    op->bufs[0].len != di_len ||
						    !op->bufs[1].handle || op->bufs[1].offset % 128 ||
						    op->bufs[1].len != 8192u * up_vec * 4u ||
						    op->bufs[2].handle || op->bufs[2].len != x_len ||
						    op->bufs[3].handle || op->bufs[3].len != y_len ||
						    op->bufs[4].handle || op->bufs[4].len != nrows * 16u ||
						    (op->bufs[2].offset | op->bufs[3].offset |
						     op->bufs[4].offset) % 128 ||
						    op->bufs[5].handle || op->bufs[5].len ||
						    op->bufs[5].offset) {
							ret = -EINVAL;
							break;
						}
					}
					if (direct && ((fw < 17 || fw > 28) || op->aux0 > (fw >= 20 && compact ? 2 : (fw >= 18)) ||
						       op->n != 512 || op->count != 2048 ||
								   !op->bufs[0].handle || op->bufs[0].len != 589824 ||
								   op->bufs[1].handle || op->bufs[1].len != 2304 ||
								   op->bufs[2].handle || op->bufs[2].len != 2048)) {
						ret = -EINVAL;
						break;
					}
					if (op->op > OPEN_CDSP_NN_HC_HMX || !op->n) {
						ret = -EINVAL;
						break;
					}
					if (!compact) {
						writel_relaxed(0, node + 0);
						writel_relaxed(op->op, node + 4);
						writel_relaxed(op->n, node + 8);
						writel_relaxed(op->count, node + 12);
						writel_relaxed(op->aux0, node + 16);
						writel_relaxed(op->aux1, node + 20);
						writel_relaxed(op->aux2, node + 24);
						writel_relaxed(op->fparam0, node + 28);
						writel_relaxed(op->fparam1, node + 32);
					}
					for (j = 0; j < 6; j++) {
						u32 len = op->bufs[j].len;
						u32 lo = 0, hi = 0;

						if (len) {
							if (!op->bufs[j].handle) {
								if ((u64)op->bufs[j].offset + len > CDSP_ARENA_SIZE) {
									ret = -ERANGE;
									break;
								}
								lo = (u32)(CDSP_ARENA_PA + op->bufs[j].offset);
								hi = 0xFFFFFFFFU;
							} else {
								struct open_cdsp_buf *b = ((direct || dense || dense_hmx) && !j) ||
									((hc || hc_hmx) && j < 2) ?
									idr_find(&ctx->bufs, op->bufs[j].handle) :
									regular_buffer(ctx, op->bufs[j].handle);
								u64 pa;

								if (!b || b->is_phys || (u64)op->bufs[j].offset + len > b->size ||
								    (b->is_dmabuf ? b->dmabuf_sgt->nents : b->sgt.nents) != 1) {
									ret = -EINVAL;
									break;
								}
								pa = ((g_cb_sids[b->cb_idx] << 32) | (u64)b->iova) + op->bufs[j].offset;
								lo = lower_32_bits(pa);
								hi = upper_32_bits(pa);
							}
						}
						if (compact) {
							if (!j) {
								writel_relaxed(lo, mailbox + 0x800 + i * 8);
								writel_relaxed(hi, mailbox + 0x804 + i * 8);
							}
							continue;
						}
						writel_relaxed(lo, node + 36 + j * 12);
						writel_relaxed(hi, node + 40 + j * 12);
						writel_relaxed(len, node + 44 + j * 12);
					}
					if (ret)
						break;
					if (direct || dense || dense_hmx)
						total_bytes += op->bufs[0].len;
					if (hc || hc_hmx)
						total_bytes += op->bufs[0].len + op->bufs[1].len;
				} else if (gn->kind == OPEN_CDSP_GRAPH_NODE_Q4I8) {
					struct open_cdsp_matmul *r = &gn->u.mm;
					struct open_cdsp_buf *b = regular_buffer(ctx, r->weight_handle);
					bool group16 = r->flags & OPEN_CDSP_MATMUL_GROUP16;
					bool q6_u8 = r->flags & OPEN_CDSP_MATMUL_Q6_U8;
					u64 weights, addr, base;
					u32 n_slots, mode;

					if (!b || b->is_phys || (r->m & 31) || !r->k || r->k > 16384 ||
					    ((group16 || q6_u8) ? (r->k & 31) : (r->k & 127)) ||
					    (b->is_dmabuf ? b->dmabuf_sgt->nents : b->sgt.nents) != 1) {
						ret = -EINVAL;
						break;
					}
					weights = q6_u8   ? (u64)(r->m / 32) * (r->k / 32) * 1152
						: group16 ? (u64)(r->m / 32) * (r->k / 32) * 640
							  : (u64)(r->m / 32) * (r->k / 128) * 2176;
					if (r->weight_offset + weights > b->size ||
					    (u64)r->x_offset + (u64)r->k * 4 > CDSP_ARENA_SIZE ||
					    (u64)r->y_offset + (u64)r->m * 4 > CDSP_ARENA_SIZE) {
						ret = -ERANGE;
						break;
					}
					addr = ((g_cb_sids[b->cb_idx] << 32) | (u64)b->iova) + r->weight_offset;
					base = round_down(addr, SZ_16M);
					n_slots = DIV_ROUND_UP_ULL(addr - base + weights, SZ_16M);
					if (n_slots > ARRAY_SIZE(ctx->windows)) {
						ret = -E2BIG;
						break;
					}
					mode = n_slots | (group16 ? 0x100U : 0U) | (q6_u8 ? 0x400U : 0U);
					writel_relaxed(1, node + 0);
					writel_relaxed(lower_32_bits(addr), node + 4);
					writel_relaxed(upper_32_bits(addr), node + 8);
					writel_relaxed(mode, node + 12);
					writel_relaxed((u32)(CDSP_ARENA_PA + r->x_offset), node + 16);
					writel_relaxed((u32)(CDSP_ARENA_PA + r->y_offset), node + 20);
					writel_relaxed(r->m, node + 24);
					writel_relaxed(r->k, node + 28);
					total_bytes += weights;
				} else {
					ret = -EINVAL;
					break;
				}
			}
			if (!ret) {
				if (ctx->arena_is_wb)
					cdsp_graph_dc(g, false);
				t0 = ktime_get_ns();
				if (compact) {
					const struct open_cdsp_nn_op *op = &g->nodes[0].u.nn;

					if (op->aux0 == 2)
						writel_relaxed(op->fparam0, mailbox + 0x880);
					ret = cdsp_cmd(38, g->count | (op->aux0 == 2 ? 0x100 : 0),
						       CDSP_ARENA_PA + op->bufs[1].offset,
						       CDSP_ARENA_PA + op->bufs[2].offset, total_bytes, &completed);
				} else {
					ret = cdsp_cmd(37, g->count, 0, 0, total_bytes, &completed);
				}
				if (ctx->arena_is_wb)
					cdsp_graph_dc(g, true);
				if (!ret) {
					g->total_cycles = readl(mailbox + 0x50);
					g->completed = completed;
					atomic64_add(ktime_get_ns() - t0, &stat_busy_ns);
					atomic64_add(total_bytes, &stat_bytes);
					atomic64_add(g->count, &stat_jobs);
					atomic64_add(g->total_cycles, &stat_cycles);
					if (completed != g->count)
						ret = -EIO;
				}
			}
			mutex_unlock(&session_lock);
		}
		mutex_unlock(&ctx->lock);
		if (!ret && copy_to_user((void __user *)arg, g, sizeof(*g)))
			ret = -EFAULT;
		kfree(g);
		return ret;
	}
	case OPEN_CDSP_IOC_ALLOC_PHYS: {
		struct open_cdsp_alloc_req req;
		struct open_cdsp_buf *buf;
		unsigned int order;
		int id;

		if (copy_from_user(&req, (void __user *)arg, sizeof(req)))
			return -EFAULT;
		if (req.size == 0 || req.size > (4UL << 20))
			return -EINVAL;

		order = get_order(req.size);
		buf = kzalloc(sizeof(*buf), GFP_KERNEL);
		if (!buf)
			return -ENOMEM;

		buf->is_phys = true;
		buf->phys_order = order;
		buf->size = PAGE_SIZE << order;
		buf->phys_page = alloc_pages(GFP_KERNEL | __GFP_ZERO |
					     ((req.flags & 1) ? GFP_DMA32 : 0), order);
		if (!buf->phys_page) {
			kfree(buf);
			return -ENOMEM;
		}
		buf->phys_addr = page_to_phys(buf->phys_page);

		mutex_lock(&ctx->lock);
		id = idr_alloc(&ctx->bufs, buf, 1, 0, GFP_KERNEL);
		mutex_unlock(&ctx->lock);
		if (id < 0) {
			open_cdsp_free_buf(buf);
			return id;
		}

		req.size = buf->size;
		req.phys_addr = (u64)buf->phys_addr;
		req.mmap_off = OPEN_CDSP_MMAP_PHYS_BASE + ((u64)id << 24);
		req.handle = (u32)id;
		if (copy_to_user((void __user *)arg, &req, sizeof(req))) {
			mutex_lock(&ctx->lock);
			buf = idr_remove(&ctx->bufs, id);
			mutex_unlock(&ctx->lock);
			if (buf && !buf->is_phys) {
				mutex_lock(&session_lock);
				banks.cb_mapped[buf->cb_idx] -= buf->size;
				mutex_unlock(&session_lock);
			}
			open_cdsp_free_buf(buf);
			return -EFAULT;
		}
		return 0;
	}
	default:
		return -ENOTTY;
	}
}

static const struct file_operations open_cdsp_fops = {
	.owner          = THIS_MODULE,
	.open           = open_cdsp_open,
	.release        = open_cdsp_release,
	.mmap           = open_cdsp_mmap,
	.unlocked_ioctl = open_cdsp_ioctl,
};

static ssize_t stats_show(struct device *dev, struct device_attribute *attr, char *buf)
{
	u64 mem_bytes = 0;
	u32 freq_mhz;
	int i;

	mutex_lock(&session_lock);
	for (i = 0; i < CDSP_MAX_CBS; i++)
		mem_bytes += banks.cb_mapped[i];
	freq_mhz = cur_pll_l ? (cur_pll_l * 192U) / 10U : 960U;
	i = sysfs_emit(buf,
		"busy_ns=%lld bytes=%lld jobs=%lld cycles=%lld freq_mhz=%u hmx=%d clients=%u mem_mb=%llu mailbox_fault=%u "
		"map_calls=%lld map_mb=%llu map_2m_mb=%llu map_thp_mb=%llu map_nents_sum=%lld\n",
		(long long)atomic64_read(&stat_busy_ns),
		(long long)atomic64_read(&stat_bytes),
		(long long)atomic64_read(&stat_jobs),
		(long long)atomic64_read(&stat_cycles),
		freq_mhz, hmx_ready ? 1 : 0, clients,
		(unsigned long long)(mem_bytes >> 20), mailbox_fault ? 1 : 0,
		(long long)atomic64_read(&stat_map_calls),
		(unsigned long long)(atomic64_read(&stat_map_bytes) >> 20),
		(unsigned long long)(atomic64_read(&stat_map_2m) >> 20),
		(unsigned long long)(atomic64_read(&stat_map_thp) >> 20),
		(long long)atomic64_read(&stat_map_nents));
	mutex_unlock(&session_lock);
	return i;
}
static DEVICE_ATTR_RO(stats);

static int match_rproc_child(struct device *dev, const void *data)
{
	return dev->class && !strcmp(dev->class->name, "remoteproc");
}

static bool cdsp_rproc_is_offline(void)
{
	struct device *rdev;
	struct rproc *rproc;
	bool offline;

	if (!g_cdsp_dev)
		return false;
	rdev = device_find_child(g_cdsp_dev, NULL, match_rproc_child);
	if (!rdev)
		return false;
	rproc = container_of(rdev, struct rproc, dev);
	offline = READ_ONCE(rproc->state) == RPROC_OFFLINE;
	put_device(rdev);
	return offline;
}

static ssize_t recover_store(struct device *dev, struct device_attribute *attr,
			     const char *buf, size_t count)
{
	struct open_cdsp_ctx *ctx, *tmp;
	struct open_cdsp_buf *obuf;
	unsigned int reclaimed = 0;
	int id, i;

	mutex_lock(&session_lock);
	if (!mailbox_fault) {
		mutex_unlock(&session_lock);
		return count;
	}
	list_for_each_entry(ctx, &sessions, node) {
		if (!ctx->released) {
			mutex_unlock(&session_lock);
			return -EBUSY;
		}
	}
	if (!cdsp_rproc_is_offline()) {
		mutex_unlock(&session_lock);
		return -EBUSY;
	}

	list_for_each_entry_safe(ctx, tmp, &sessions, node) {
		if (ctx->arena_cpu) {
			dma_free_wc(ctx->arena_dev, ctx->arena_size, ctx->arena_cpu, ctx->arena_dma);
			banks.cb_mapped[ctx->arena_cb] -= ctx->arena_size;
		}
		idr_for_each_entry(&ctx->bufs, obuf, id) {
			if (!obuf->is_phys)
				banks.cb_mapped[obuf->cb_idx] -= obuf->size;
			open_cdsp_free_buf(obuf);
		}
		idr_destroy(&ctx->bufs);
		list_del(&ctx->node);
		kfree(ctx);
		reclaimed++;
	}
	clients = 0;
	arena_wb_users = 0;
	arena_wc_users = 0;
	owner = NULL;
	direct = NULL;
	raw_owner = NULL;
	inflight_ctx = NULL;
	active_pa = CDSP_ARENA_PA;
	hmx_ready = false;
	cur_pll_l = 0;

	for (id = 0; id < CDSP_MAX_CBS; id++) {
		if (banks.cb_pdev[id])
			platform_device_unregister(banks.cb_pdev[id]);
		of_node_put(banks.cb_np[id]);
	}
	memset(&banks, 0, sizeof(banks));

	for (i = 0; i < g_num_icc; i++)
		icc_set_bw(g_icc_paths[i], 0, 0);
	open_cdsp_set_nsp_boost(false);

	memset_io(mailbox, 0, 0x620);
	wmb();
	WRITE_ONCE(mailbox_fault, false);
	if (quarantine_module_held) {
		quarantine_module_held = false;
		module_put(THIS_MODULE);
	}
	mutex_unlock(&session_lock);
	pr_info("open_cdsp: quarantine cleared after remoteproc offline (%u contexts reclaimed)\n",
		reclaimed);
	return count;
}
static DEVICE_ATTR_WO(recover);

static struct attribute *open_cdsp_attrs[] = {
	&dev_attr_stats.attr,
	&dev_attr_recover.attr,
	NULL,
};
ATTRIBUTE_GROUPS(open_cdsp);

static struct miscdevice open_cdsp_misc = {
	.minor  = MISC_DYNAMIC_MINOR,
	.name   = "open-cdsp",
	.fops   = &open_cdsp_fops,
	.groups = open_cdsp_groups,
	.mode   = 0666,
};

static int __init open_cdsp_init(void)
{
	int i, ret;

	g_cdsp_dev = bus_find_device_by_name(&platform_bus_type, NULL, CDSP_DEV_NAME);
	if (!g_cdsp_dev) {
		pr_err("open_cdsp: %s not found\n", CDSP_DEV_NAME);
		return -ENODEV;
	}

	g_num_icc = 0;
	for (i = 0; i < MAX_ICC_PATHS; i++) {
		struct icc_path *p = of_icc_get_by_index(g_cdsp_dev, i);

		if (IS_ERR_OR_NULL(p))
			break;
		g_icc_paths[g_num_icc++] = p;
	}
	pr_info("open_cdsp: attached to %s (%d ICC paths)\n", CDSP_DEV_NAME, g_num_icc);

	mailbox = ioremap(CDSP_MBOX_PA, CDSP_MBOX_SIZE);
	ret = mailbox ? misc_register(&open_cdsp_misc) : -ENOMEM;
	if (ret) {
		if (mailbox)
			iounmap(mailbox);
		for (i = 0; i < g_num_icc; i++)
			icc_put(g_icc_paths[i]);
		put_device(g_cdsp_dev);
		return ret;
	}
	return 0;
}

static void __exit open_cdsp_exit(void)
{
	int i;

	misc_deregister(&open_cdsp_misc);
	if (arena_wb_map) {
		memunmap(arena_wb_map);
		arena_wb_map = NULL;
	}
	iounmap(mailbox);
	open_cdsp_set_nsp_boost(false);
	for (i = 0; i < g_num_icc; i++) {
		icc_set_bw(g_icc_paths[i], 0, 0);
		icc_put(g_icc_paths[i]);
	}
	put_device(g_cdsp_dev);
}

module_init(open_cdsp_init);
module_exit(open_cdsp_exit);

MODULE_LICENSE("GPL");
MODULE_IMPORT_NS("DMA_BUF");
MODULE_AUTHOR("justririll");
MODULE_DESCRIPTION("Clean-room /dev/open-cdsp driver (ICC bandwidth + SMMU DMA + mailbox mmap)");
