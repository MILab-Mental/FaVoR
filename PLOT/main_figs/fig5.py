"""Fig. 5 - FaVoR pretraining framework (reference: MARS Fig. 5). Illustration pending: exact layout blocks."""
import common as C

EDGE = "#D9D9D9"


def main():
    cv = C.Canvas(1633, 936, width_mm=180)
    frame = dict(ec=EDGE, lw=0.9, r=4)
    # 3 outer zones + 2 blue auxiliary boxes + 2 peach core-module boxes matching MARS Fig. 5
    cv.rounded(2, 2, 1631, 612, "#FCFFF9", **frame)
    cv.rounded(4, 622, 1254, 934, "#FAF5F5", **frame)
    cv.rounded(1272, 622, 1631, 934, "#FCFCFC", **frame)
    cv.rounded(18, 14, 471, 284, "#E7EEF6", ec="#DAE9FD", r=22, z=-4)
    cv.rounded(968, 10, 1626, 310, "#E7EEF6", ec="#DAE9FD", r=22, z=-4)
    cv.rounded(474, 352, 798, 538, "#FBE3D6", r=22, z=-4)
    cv.rounded(518, 688, 768, 798, "#FBE3D6", r=22, z=-4)
    note = dict(color=C.GRAY["ph_text"], style="italic", fontsize=C.FS["label"] + 0.8)
    cv.text(244, 150, "Auxiliary objectives\n(placeholder)", **note)
    cv.text(1297, 160, "SIGReg & cross-view alignment\n(placeholder)", **note)
    cv.text(636, 445, "Audio-visual fusion\n& predictor", **note)
    cv.text(643, 743, "Target / EMA branch", **note)
    cv.text(1450, 778, "Arrow legend\n(placeholder)", **note)
    cv.save("fig5")


if __name__ == "__main__":
    main()
