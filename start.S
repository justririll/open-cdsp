/*
 * Minimal clean-room bare-metal Hexagon V73 firmware for Qualcomm X1E80100 CDSP (EL2).
 * Boots at physical address 0x8b900000 (MMU off), dumps Q6 core identification
 * and live cycle counter into shared DDR at 0x8b904000.
 */

.section .text.boot, "ax"
.global _start
.p2align 8
_start:
    /* Base address of telemetry struct in DDR: 0x8b904000 */
    r10 = ##0x8b904000

    /* Write magic "CDSP" (0x43445350) and version 1 */
    r0 = ##0x43445350
    memw(r10 + #0x00) = r0
    r0 = #1
    memw(r10 + #0x04) = r0

    /* Read Hexagon system registers (supervisor mode at reset):
     *   htid    = hardware thread ID
     *   rev     = core revision
     *   syscfg  = system configuration
     *   cfgbase = QDSP6SS config base >> 16
     */
    r0 = htid
    memw(r10 + #0x08) = r0
    r0 = rev
    memw(r10 + #0x0c) = r0
    r0 = syscfg
    memw(r10 + #0x10) = r0
    r0 = cfgbase
    memw(r10 + #0x14) = r0

    /* Read initial pcycle counter (s31:30 on Hexagon V73) */
    r1:0 = s31:30
    memw(r10 + #0x18) = r0
    memw(r10 + #0x1c) = r1

    /* Counter r11 = 0 */
    r11 = #0
    syncht

.Lloop:
    r11 = add(r11, #1)
    memw(r10 + #0x20) = r11
    r1:0 = s31:30
    memw(r10 + #0x24) = r0
    memw(r10 + #0x28) = r1
    syncht
    jump .Lloop
