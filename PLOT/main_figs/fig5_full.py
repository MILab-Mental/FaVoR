"""Fig. 5 (Full) - FaVoR Audio-Visual Pretraining & Clinical MIL Adaptation Framework."""
import common as C

EDGE = "#D9D9D9"


def main():
    cv = C.Canvas(1633, 936, width_mm=180)
    frame = dict(ec=EDGE, lw=0.9, r=4)
    cv.rounded(2, 2, 1631, 612, "#FCFFF9", **frame)
    cv.rounded(4, 622, 1254, 934, "#FAF5F5", **frame)
    cv.rounded(1272, 622, 1631, 934, "#FCFCFC", **frame)
    cv.rounded(18, 14, 471, 284, "#E7EEF6", ec="#DAE9FD", r=22, z=-4)
    cv.rounded(968, 10, 1626, 310, "#E7EEF6", ec="#DAE9FD", r=22, z=-4)
    cv.rounded(474, 352, 798, 538, "#FBE3D6", r=22, z=-4)
    cv.rounded(518, 688, 768, 798, "#FBE3D6", r=22, z=-4)
    note = dict(color=C.GRAY["ph_text"], style="italic", fontsize=C.FS["label"] + 0.2, linespacing=1.35)
    cv.text(244, 150, "Unimodal initialization\nV-JEPA 2 (ViT-L) &\nemotion2vec_plus_large", **note)
    cv.text(1297, 160, "LeJEPA latent prediction\n& SIGReg isotropic regularization", **note)
    cv.text(636, 445, "Global–local audio-visual\nfusion & predictor", **note)
    cv.text(643, 743, "EMA target branch &\nInstance-8 MIL head", **note)
    cv.text(1450, 778, "Arrow legend\n(placeholder)", **note)
    cv.save("fig5_full")


if __name__ == "__main__":
    main()
