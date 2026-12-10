"""YOLOv8n at 640x640 (ultralytics yolov8.yaml, nc 80), FP32, 1 GHz. [M]: recalled.

Width 0.25 / depth 0.33: Conv 3-16 s2, 16-32 s2, C2f 32 x1, 32-64 s2, C2f 64 x2, 64-128 s2,
C2f 128 x2, 128-256 s2, C2f 256 x1, SPPF 256; FPN / PAN (up + cat + C2f at 40, 80, then
down at 40, 20); decoupled Detect: box 3x3 64, 3x3 64, 1x1 64 (DFL, reg_max 16), cls 3x3 80,
3x3 80, 1x1 80; SiLU everywhere, BN folded. C2f = cv1 1x1, chunk 2, n bottlenecks on the
second chunk, concat, cv2 1x1.

Route: the conv router (SiLU in conv2d_tm_c3 / c64b, conv2d_cm_s2 for the stride-2 convs,
conv2d_tm_agg for cin 128 / 256, conv2d_cm_s1 where it wins at the 80x80 / 40x40 Detect
convs); each C2f on the cheaper of the token-major path and the whole-C2f channel-major path
(pwconv2d_cm + conv2d_cm_smallcout, chunk and concat free). [E] concat / chunk repack,
nearest x2 upsample, the SPPF 5x5 pools, SiLU row passes on the cm path.
"""

from __future__ import annotations

from pai_mapping.core import Conv, Model, cdiv, convert_cycles, cycles_of, kernel_test, load

ID = "yolov8n"
TITLE = "YOLOv8n (640^2)"
DOCS_M = 38.9
PORTED_M = 38.6
DOCS_NOTE = "the cm chain stem -> C2f 32 -> C2f 64 pays no converts in between, the cls tail (3x3 80, 1x1 80) chains on cm planes at 40 and 20; the docs priced each conv alone (-0.35 M)"

BACKBONE, NECK, HEADS, DECODE = "Backbone", "Neck (FPN/PAN)", "Detect heads", "Decode"


def _c2f_tm(m: Model, tag: str, ci: int, co: int, size: tuple[int, int, bool]) -> None:
    n, h, shortcut = size
    cc, px = co // 2, h * h
    m.conv(f"{tag} cv1 {ci}->{2 * cc}", Conv(ci, 2 * cc, h, h, 1, 1, 0, act=2))
    m.repack(f"{tag} chunk lanes", px, cc)
    for i in range(n):
        m.conv(f"{tag} b{i} 3x3 {cc}", Conv(cc, cc, h, h, 3, 1, 1, act=2))
        m.conv(f"{tag} b{i} 3x3 {cc} +res", Conv(cc, cc, h, h, 3, 1, 1, act=2, res=int(shortcut)))
    m.repack(f"{tag} concat {(2 + n) * cc} ch", px, (2 + n) * cc)
    m.conv(f"{tag} cv2 {(2 + n) * cc}->{co}", Conv((2 + n) * cc, co, h, h, 1, 1, 0, act=2))


def _c2f_cm(
    m: Model, tag: str, ci: int, co: int, size: tuple[int, int, bool], io: str = "io"
) -> None:
    """The whole C2f on cm planes: chunk / concat free, SiLU a separate row pass [E].

    ``io`` names the converts paid: "i" tm -> cm in, "o" cm -> tm out (none inside a cm chain).
    """
    n, h, shortcut = size
    cc = co // 2
    pw = cycles_of("convolutions", "pwconv2d_cm")
    small = cycles_of("convolutions", "conv2d_cm_smallcout")
    pack = kernel_test("convolutions", "pwconv2d_cm").PACK
    nb = pack.geometry(dict(h=h, w=h, pad=1))["nb"]
    if "i" in io:
        m.add(
            f"{tag} tm->cm convert {ci} ch", "cm_tm_convert_bf", 1, convert_cycles(ci, h, h, True)
        )

    def pwc(a, b):
        return pw(dict(cin=a, cout=b, h=h, w=h, pad=1, act=1, res=False))

    m.add(
        f"{tag} cv1 {ci}->{2 * cc} (pwconv2d_cm silu)",
        "pwconv2d_cm",
        1,
        pwc(ci, 2 * cc),
        ci * 2 * cc * h * h,
    )
    for i in range(n):
        for j in range(2):
            geo = dict(cin=cc, cout=cc, h=h, w=h, k=3, acc=False, extra=0)
            m.add(
                f"{tag} b{i}.{j} 3x3 {cc} (cm smallcout)",
                "conv2d_cm_smallcout",
                1,
                small(geo),
                cc * cc * 9 * h * h,
            )
            extra = 2 if shortcut and j else 0
            m.add(
                f"{tag} b{i}.{j} silu row pass [E]",
                "[E] ACTIVATE rows",
                1,
                cc * nb * (3 + extra),
                0,
                " [E]",
            )
    m.add(
        f"{tag} cv2 {(2 + n) * cc}->{co} (pwconv2d_cm silu)",
        "pwconv2d_cm",
        1,
        pwc((2 + n) * cc, co),
        (2 + n) * cc * co * h * h,
    )
    if "o" in io:
        m.add(
            f"{tag} cm->tm convert {co} ch", "cm_tm_convert_bf", 1, convert_cycles(co, h, h, False)
        )


def _c2f(m: Model, tag: str, ci: int, co: int, size: tuple[int, int, bool]) -> None:
    """One C2f on the cheaper of its tm and cm paths."""
    n, h, shortcut = size
    tm = Model().at(m.current)
    _c2f_tm(tm, tag, ci, co, size)
    cm = Model().at(m.current)
    try:
        if co // 2 > 64:
            raise ValueError("conv2d_cm_smallcout takes cout <= 64")
        _c2f_cm(cm, tag, ci, co, (n, h, shortcut))
    except ValueError:
        m.extend(tm)
        return
    m.extend(cm if cm.cycles() < tm.cycles() else tm)


def _s2_conv(m: Model, name: str, cin: int, cout: int, h: int, split: bool) -> None:
    """conv2d_cm_s2 (SiLU) on a pad-1 cm plane; ``split`` pays cm_phase_split first."""
    ho = h // 2
    body = cycles_of("convolutions", "conv2d_cm_s2")(dict(cin=cin, cout=cout, ho=ho, wo=ho, act=1))
    walk = load("convolutions/cm_phase_split/walk.py").walk
    cyc = body + (walk({"channels": cin, "h": h, "w": h}) if split else 0)
    note = "cm_phase_split + conv2d_cm_s2" if split else "conv2d_cm_s2 (host phase planes)"
    m.add(name, note, 1, cyc, cin * cout * 9 * ho * ho)


def _cm_chain(m: Model) -> None:
    """stem -> 16->32 -> C2f 32 -> 32->64 -> C2f 64 stay on cm planes; one convert out."""
    _s2_conv(m, "stem 3->16 s2", 3, 16, 640, split=False)
    _s2_conv(m, "conv 16->32 s2", 16, 32, 320, split=True)
    _c2f_cm(m, "C2f 32", 32, 32, (1, 160, True), io="")
    _s2_conv(m, "conv 32->64 s2", 32, 64, 160, split=True)
    _c2f_cm(m, "C2f 64 x2", 64, 64, (2, 80, True), io="o")


def _backbone(m: Model) -> tuple[int, int, int]:
    def conv(name, cin, cout, h, k, s):
        m.conv(name, Conv(cin, cout, h, h, k, s, k // 2, act=2))

    m.at(BACKBONE)
    _cm_chain(m)
    p3 = 80
    conv("conv 64->128 s2", 64, 128, p3, 3, 2)
    p4 = p3 // 2
    _c2f(m, "C2f 128 x2", 128, 128, (2, p4, True))
    conv("conv 128->256 s2", 128, 256, p4, 3, 2)
    p5 = p4 // 2
    _c2f(m, "C2f 256", 256, 256, (1, p5, True))
    conv("SPPF cv1 256->128", 256, 128, p5, 1, 1)
    m.add(
        "SPPF 3x maxpool 5x5 s1 on 128 ch @20 [E]",
        "[E] ACC.MAX windows",
        1,
        3 * 10 * p5 * p5 + 20,
        0,
        " [E]",
    )
    m.repack("SPPF concat 512", p5 * p5, 512)
    conv("SPPF cv2 512->256", 512, 256, p5, 1, 1)
    return p3, p4, p5


def _neck(m: Model, p3: int, p4: int, p5: int) -> None:
    m.at(NECK)
    m.upsample2("up 256 @20->40", p4, 256)
    m.repack("cat 256+128", p4 * p4, 384)
    _c2f(m, "C2f 128 @40 (head)", 384, 128, (1, p4, False))
    m.upsample2("up 128 @40->80", p3, 128)
    m.repack("cat 128+64", p3 * p3, 192)
    _c2f(m, "C2f 64 @80 (P3)", 192, 64, (1, p3, False))
    m.conv("conv 64->64 s2", Conv(64, 64, p3, p3, 3, 2, 1, act=2))
    m.repack("cat 64+128", p4 * p4, 192)
    _c2f(m, "C2f 128 @40 (P4)", 192, 128, (1, p4, False))
    m.conv("conv 128->128 s2", Conv(128, 128, p4, p4, 3, 2, 1, act=2))
    m.repack("cat 128+256", p5 * p5, 384)
    _c2f(m, "C2f 256 @20 (P5)", 384, 256, (1, p5, False))


def _cls_cm_steps(m: Model, steps: list[tuple[str, int, int]], hh: int) -> None:
    """A run of conv2d_cm_s1 / pwconv2d_cm steps on cm planes, one convert in and out."""
    s1 = cycles_of("convolutions", "conv2d_cm_s1")
    pw = cycles_of("convolutions", "pwconv2d_cm")
    m.add(
        f"cls tm->cm convert {steps[0][1]} ch @{hh}",
        "cm_tm_convert_bf",
        1,
        convert_cycles(steps[0][1], hh, hh, True),
    )
    for kind, cin, cout in steps:
        if kind == "s1":
            cyc = s1(dict(cin=cin, cout=cout, h=hh, w=hh, act=1))
            m.add(
                f"cls 3x3 {cin}->{cout} @{hh} (cm)",
                "conv2d_cm_s1",
                1,
                cyc,
                cin * cout * 9 * hh * hh,
            )
        else:
            cyc = pw(dict(cin=cin, cout=cout, h=hh, w=hh, pad=1, act=0, res=False))
            m.add(f"cls 1x1 {cin}->{cout} @{hh} (cm)", "pwconv2d_cm", 1, cyc, cin * cout * hh * hh)
    m.add(
        f"cls cm->tm convert {steps[-1][2]} ch @{hh}",
        "cm_tm_convert_bf",
        1,
        convert_cycles(steps[-1][2], hh, hh, False),
    )


def _cls_branch(m: Model, ch: int, hh: int) -> None:
    """cls 3x3 ch->80, 3x3 80, 1x1 80: the router per conv, or a cm chain over the last two / all three."""
    plain = Model().at(m.current)
    plain.conv(f"cls 3x3 {ch}->80 @{hh}", Conv(ch, 80, hh, hh, 3, 1, 1, act=2))
    plain.conv(f"cls 3x3 80 @{hh}", Conv(80, 80, hh, hh, 3, 1, 1, act=2))
    plain.conv(f"cls 1x1 80->80 @{hh}", Conv(80, 80, hh, hh, 1, 1, 0))
    options = [plain]
    if hh <= 126:
        whole = Model().at(m.current)
        _cls_cm_steps(whole, [("s1", ch, 80), ("s1", 80, 80), ("pw", 80, 80)], hh)
        tail = Model().at(m.current)
        tail.conv(f"cls 3x3 {ch}->80 @{hh}", Conv(ch, 80, hh, hh, 3, 1, 1, act=2, cm=False))
        _cls_cm_steps(tail, [("s1", 80, 80), ("pw", 80, 80)], hh)
        options += [whole, tail]
    m.extend(min(options, key=Model.cycles))


def _detect(m: Model, p3: int, p4: int, p5: int) -> None:
    m.at(HEADS)
    for ch, hh in ((64, p3), (128, p4), (256, p5)):
        m.conv(f"box 3x3 {ch}->64 @{hh}", Conv(ch, 64, hh, hh, 3, 1, 1, act=2))
        m.conv(f"box 3x3 64 @{hh}", Conv(64, 64, hh, hh, 3, 1, 1, act=2))
        m.conv(f"box 1x1 64->64 @{hh}", Conv(64, 64, hh, hh, 1, 1, 0))
        _cls_branch(m, ch, hh)
    anchors = p3 * p3 + p4 * p4 + p5 * p5
    m.at(DECODE)
    m.softmax_groups(f"DFL softmax G16 x4 sides ({anchors} anchors)", 1, anchors, 64, 16)
    m.gemm("DFL expectation 64->4 (block-diag dot)", (anchors, 64, 4))
    m.add(
        "box = anchors +- dist * stride; sigmoid cls; threshold [E]",
        "[E] rows",
        1,
        6 * (2 * anchors + 4) + 2 * cdiv(anchors * 80, 128) * 4,
        0,
        " [E]",
    )
    m.add("NMS + top-k: HOST", "HOST", 1, 0)


def build() -> Model:
    m = Model(TITLE)
    p3, p4, p5 = _backbone(m)
    _neck(m, p3, p4, p5)
    _detect(m, p3, p4, p5)
    return m
