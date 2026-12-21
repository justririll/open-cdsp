/* Hexagon V73 int8 HMX matrix-multiply and bias/convert/store packets. */
	.text
	.p2align 4
	.global sr_mac
	.type sr_mac, @function
/* sr_mac(act, act_ctrl, wgt, wgt_ctrl) */
sr_mac:
	{ activation.ub = mxmem(r0, r1):deep
	  weight.b = mxmem(r2, r3) }
	{ jumpr r31 }
	.size sr_mac, .-sr_mac

	.p2align 4
	.global sr_store
	.type sr_store, @function
/* sr_store(out, bias): out = clamp(floor((acc + bias) * scale / 512), 0, 255) */
sr_store:
	{ bias = mxmem2(r1) }
	{ r3 = #0 }
	{ cvt.ub = acc(r3) }
	{ mxmem(r0, r3) = cvt }
	{ jumpr r31 }
	.size sr_store, .-sr_store

	.p2align 4
	.global sr_clracc
	.type sr_clracc, @function
sr_clracc:
	{ mxclracc }
	{ jumpr r31 }
	.size sr_clracc, .-sr_clracc

	.p2align 4
	.global sr_flush_hf
	.type sr_flush_hf, @function
/* sr_flush_hf(scratch 8 KB, bias): one fp16 packet and store, leaves the
 * unit in a known state at the end of a call */
sr_flush_hf:
	{ r2 = add(r0, #2048)
	  r3 = ##2047 }
	{ r4 = ##2172 }
	{ activation.hf = mxmem(r0, r4):deep
	  weight.hf = mxmem(r2, r3) }
	{ bias = mxmem2(r1) }
	{ r5 = #2 }
	{ cvt.hf = acc(r5) }
	{ r6 = add(r0, #4096)
	  r7 = #0 }
	{ mxmem(r6, r7) = cvt }
	{ jumpr r31 }
	.size sr_flush_hf, .-sr_flush_hf

/* ---- Dual-accumulator ("weight deep") and bias-set packet variants ---- */

	.p2align 4
	.global sr_mac_w2
	.type sr_mac_w2, @function
/* sr_mac_w2(act, act_ctrl, wgt, wgt_ctrl): 64 filters ("weight deep"),
 * results in both accumulators */
sr_mac_w2:
	{ activation.ub = mxmem(r0, r1):deep
	  weight.b = mxmem(r2, r3):deep }
	{ jumpr r31 }
	.size sr_mac_w2, .-sr_mac_w2

	.p2align 4
	.global sr_bias
	.type sr_bias, @function
/* sr_bias(bias | set): load bias register set (low two address bits) */
sr_bias:
	{ bias = mxmem2(r0) }
	{ jumpr r31 }
	.size sr_bias, .-sr_bias

	.p2align 4
	.global sr_cvt_store
	.type sr_cvt_store, @function
/* sr_cvt_store(out, sel): convert the primary accumulator with bias set
 * sel (bits 13:12), clear it and swap accumulators; store the block */
sr_cvt_store:
	{ r2 = #0 }
	{ cvt.ub = acc(r1) }
	{ mxmem(r0, r2) = cvt }
	{ jumpr r31 }
	.size sr_cvt_store, .-sr_cvt_store

	.p2align 4
	.global sr_cvt_store_retain
	.type sr_cvt_store_retain, @function
/* sr_cvt_store_retain(out, sel): like sr_cvt_store but r1 has acc bit0=1
 * (retain accumulator; r1 also selects bias register set in bits 13:12) */
sr_cvt_store_retain:
	{ r2 = #0 }
	{ cvt.ub = acc(r1) }
	{ mxmem(r0, r2) = cvt }
	{ jumpr r31 }
	.size sr_cvt_store_retain, .-sr_cvt_store_retain
