/* SPDX-License-Identifier: GPL-2.0-only */
#include "open_cdsp_uapi.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

static void rejected(int fd, struct open_cdsp_matmul r, int error)
{
	assert(ioctl(fd, OPEN_CDSP_IOC_MATMUL, &r) == -1 && errno == error);
}

int main(void)
{
	int fd = open("/dev/open-cdsp", O_RDWR | O_CLOEXEC);
	struct open_cdsp_caps caps;
	struct open_cdsp_bw_req bw = {20000000, 20000000};
	struct open_cdsp_matmul r = {
		.m = 32, .k = 1024, .n = 1, .weight_offset = 0x100000,
		.x_offset = 0, .y_offset = 0x80000,
	};

	assert(fd >= 0);
	assert(!ioctl(fd, OPEN_CDSP_IOC_GET_CAPS, &caps));
	assert(caps.abi == 1 && (caps.formats & 15) == 15);
	assert(!ioctl(fd, OPEN_CDSP_IOC_SET_BW, &bw));
	unsigned char *p = mmap(NULL, caps.arena_bytes, PROT_READ | PROT_WRITE,
				MAP_SHARED, fd, OPEN_CDSP_MMAP_ARENA_OFF);
	assert(p != MAP_FAILED);
	printf("ABI %u firmware %u arena %u\n", caps.abi, caps.firmware, caps.arena_bytes);
	struct open_cdsp_matmul bad = r;
	bad.y_offset = 0;
	rejected(fd, bad, ERANGE);
	bad = r;
	bad.weight_offset = 0xffffff80;
	rejected(fd, bad, ERANGE);
	bad = r;
	bad.weight_handle = 42;
	rejected(fd, bad, ENOENT);
	bad = r;
	bad.format = 99;
	rejected(fd, bad, EINVAL);
	bad = r;
	bad.k = 1023;
	rejected(fd, bad, EINVAL);
	bad = r;
	bad.flags = 1;
	rejected(fd, bad, EINVAL);
	bad.flags = OPEN_CDSP_MATMUL_GROUP16;
	if (caps.features & OPEN_CDSP_FEATURE_GROUP16) {
		bad.k = 768;
		rejected(fd, bad, EINVAL);
		bad.k = 1024;
		bad.flags |= OPEN_CDSP_MATMUL_AFFINE;
		if (caps.features & OPEN_CDSP_FEATURE_GROUP16_AFFINE) {
			bad.format = OPEN_CDSP_Q4_VECTOR;
			bad.y_offset = 1280;
			rejected(fd, bad, ERANGE);
			bad.y_offset = r.y_offset;
			bad.format = OPEN_CDSP_Q8_VECTOR;
		}
		rejected(fd, bad, EINVAL);
		bad.flags = OPEN_CDSP_MATMUL_GROUP16;
		bad.format = OPEN_CDSP_INT8;
		rejected(fd, bad, EINVAL);
		bad.format = OPEN_CDSP_Q4_HMX;
		bad.n = 32;
		rejected(fd, bad, EINVAL);
		bad.format = OPEN_CDSP_Q4_VECTOR;
		bad.n = 1;
		bad.y_offset = 1152; // The second scale vector overlaps Y.
		rejected(fd, bad, ERANGE);
	} else {
		rejected(fd, bad, EINVAL);
	}
	bad = r;
	bad.flags = OPEN_CDSP_MATMUL_SHARED_PLANE | OPEN_CDSP_MATMUL_AFFINE;
	rejected(fd, bad, EINVAL);
	bad.k = 512;
	bad.format = OPEN_CDSP_Q8_VECTOR;
	rejected(fd, bad, EINVAL);
	bad.format = OPEN_CDSP_Q4_VECTOR;
	bad.flags |= OPEN_CDSP_MATMUL_GROUP16;
	rejected(fd, bad, EINVAL);
	bad.flags = OPEN_CDSP_MATMUL_SHARED_PLANE;
	rejected(fd, bad, EINVAL);
	bad = r;
	bad.format = OPEN_CDSP_Q4_HMX;
	bad.n = 2;
	rejected(fd, bad, EINVAL);
	bad.n = 1;
	bad.y_offset = 2 * bad.k;
	rejected(fd, bad, caps.features & OPEN_CDSP_FEATURE_HMX_DECODE ? ERANGE : EINVAL);
	if (!(caps.features & OPEN_CDSP_FEATURE_MULTI))
		assert(open("/dev/open-cdsp", O_RDWR) == -1 && errno == EBUSY);

	/* Constant inputs also exercise both per-block scale arrays. */
	for (r.format = 0; r.format <= OPEN_CDSP_Q8_BATCH && (caps.formats & (1U << r.format)); ++r.format) {
		int hmx = r.format == OPEN_CDSP_Q4_HMX;
		r.n = r.format == OPEN_CDSP_Q8_BATCH ? 7 : hmx ? 32 : r.format == OPEN_CDSP_Q4_BATCH ? 4 : 1;
		unsigned char *w = p + r.weight_offset;
		unsigned char *y = p + r.y_offset;
		memset(y, 0xff, r.m*r.n*4);
		if (hmx) {
			for (int i = 0; i < 32; ++i) {
				for (int j = 0; j < 64; ++j)
					((_Float16 *)(w+640*i))[j] = 1;
				memset(w+640*i+128, 0x99, 512);
			}
			for (unsigned i = 0; i < r.k*r.n; ++i)
				((_Float16 *)p)[i] = 1;
		} else {
			int q8 = r.format == OPEN_CDSP_Q8_VECTOR || r.format == OPEN_CDSP_Q8_BATCH;
			int len = q8 ? 1024 : 512;
			for (unsigned i = 0; i < r.m; ++i) {
				memset(w, q8 ? 1 : 0x99, len);
				for (int j = 0; j < 32; ++j)
					((float *)(w+len))[j] = 1;
				w += len + 128;
			}
			unsigned group = q8 ? 1 : r.n;
			for (unsigned t = 0; t < r.n; t += group) {
				unsigned char *x = p + t * 1152;
				memset(x, 1, r.k * group);
				for (unsigned j = 0; j < 32 * group; ++j)
					((float *)(x + r.k * group))[j] = 1;
			}
		}
		if (ioctl(fd, OPEN_CDSP_IOC_MATMUL, &r)) {
			perror("MATMUL");
			return 1;
		}
		if (r.format == OPEN_CDSP_Q4_VECTOR && (caps.features & OPEN_CDSP_FEATURE_QUEUE)) {
			struct open_cdsp_queue q = {0};
			assert(ioctl(fd, OPEN_CDSP_IOC_SUBMIT, &q) == -1 && errno == EINVAL);
			q.count = OPEN_CDSP_QUEUE_MAX + 1;
			assert(ioctl(fd, OPEN_CDSP_IOC_SUBMIT, &q) == -1 && errno == EINVAL);
			q.count = 2;
			q.jobs[0] = q.jobs[1] = r;
			q.jobs[0].cycles = q.jobs[1].cycles = 0;
			q.jobs[1].y_offset = r.x_offset;
			memset(y, 0, 256);
			assert(ioctl(fd, OPEN_CDSP_IOC_SUBMIT, &q) == -1 && errno == ERANGE);
			assert(*(float *)y == 0);
			q.jobs[1].y_offset = r.y_offset + 128;
			assert(!ioctl(fd, OPEN_CDSP_IOC_SUBMIT, &q));
			assert(q.completed == 2 && q.jobs[0].cycles && q.jobs[1].cycles);
			for (unsigned i = 0; i < 64; ++i)
				assert(fabsf(((float *)y)[i] - 1024) <= 0.1f);
		}
		printf("format %u cycles %u first %f\n", r.format, r.cycles,
		       hmx ? (float)*(_Float16 *)y : *(float *)y);
		assert(r.cycles);
		for (unsigned i = 0; i < r.m*r.n; ++i) {
			float v = hmx ? (float)((_Float16 *)y)[i] : ((float *)y)[i];
			/* Allow one FP16 ULP after the QFloat scale conversion. */
			if (!(fabsf(v-1024) <= (hmx ? 1.0f : 0.1f))) {
				fprintf(stderr, "index %u got %f expected 1024\n", i, v);
				return 1;
			}
		}
	}
	if (caps.features & OPEN_CDSP_FEATURE_Q8_AFFINE) {
		struct open_cdsp_matmul a = r;
		a.flags = OPEN_CDSP_MATMUL_AFFINE;
		a.format = OPEN_CDSP_Q8_VECTOR;
		a.n = 1;
		a.y_offset = 1152;
		rejected(fd, a, ERANGE);
		a.y_offset = r.y_offset;
		for (unsigned i = 0; i < a.m + 7; ++i) {
			int input = i >= a.m;
			unsigned row = input ? i - a.m : i;
			unsigned char *v = p + (input ? a.x_offset : a.weight_offset) + row * 1280;
			memset(v, 1, 1024);
			for (int b = 0; b < 32; ++b) {
				((float *)(v + 1024))[b] = input ? row + 1 : 1;
				((float *)(v + 1152))[b] = input ? 32 * (row + 1) : -(float)row / 32;
			}
		}
		for (int batch = 0; batch <= 1; ++batch) {
			a.format = batch ? OPEN_CDSP_Q8_BATCH : OPEN_CDSP_Q8_VECTOR;
			a.n = batch ? 7 : 1;
			assert(!ioctl(fd, OPEN_CDSP_IOC_MATMUL, &a));
			for (unsigned t = 0; t < a.n; ++t)
				for (unsigned i = 0; i < a.m; ++i) {
					float result = ((float *)(p + a.y_offset))[t * a.m + i];
					assert(fabsf(result - (1024 - 32 * i) * (t + 1)) < 0.1f);
				}
			printf("affine Q8 N=%u OK\n", a.n);
		}
	}
	if (caps.formats & (1U << OPEN_CDSP_INT8)) {
		r.format = OPEN_CDSP_INT8;
		r.m = 37;
		r.n = 33;
		rejected(fd, r, EINVAL);
		r.n = 1;
		r.k = 129;
		rejected(fd, r, EINVAL);
		int8_t *w = (int8_t *)p + r.weight_offset, *x = (int8_t *)p;
		int32_t *y = (int32_t *)(p + r.y_offset);
		unsigned ns[] = {1, 2, 3, 4, 7, 32};
		unsigned ks[] = {128, 1024, 8192, 16384};
		for (unsigned h = 0; h < sizeof(ks)/sizeof(ks[0]); ++h) {
			r.k = ks[h];
			for (unsigned j = 0; j < r.k * r.m; ++j)
				w[j] = (int8_t)(j * 17 + j / r.k * 23);
			for (unsigned j = 0; j < r.k * 32; ++j)
				x[j] = (int8_t)(j * 31 + j / r.k * 19);
			for (unsigned z = 0; z < sizeof(ns)/sizeof(ns[0]); ++z) {
				r.n = ns[z];
				struct open_cdsp_queue q = {.count = 1, .jobs = {r}};
				y[r.m * r.n] = 1234567;
				assert(!ioctl(fd, OPEN_CDSP_IOC_SUBMIT, &q) && q.completed == 1);
				assert(y[r.m * r.n] == 1234567);
				for (unsigned t = 0; t < r.n; ++t)
					for (unsigned i = 0; i < r.m; ++i) {
						int32_t ref = 0;
						for (unsigned j = 0; j < r.k; ++j)
							ref += x[t*r.k+j] * w[i*r.k+j];
						assert(y[t*r.m+i] == ref);
					}
				printf("INT8 K=%u N=%u cycles %u exact\n", r.k, r.n, q.jobs[0].cycles);
			}
		}
	}
	munmap(p, caps.arena_bytes);
	close(fd);
	return 0;
}
