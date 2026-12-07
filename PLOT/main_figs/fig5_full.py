"""Fig. 5 (Full) - FaVoR Audio-Visual Pretraining & Clinical MIL Adaptation Framework."""
import common as C
import schematics as S


def main():
    cv = C.Canvas(1633, 960, width_mm=180)
    S.draw_fig5_architecture(cv)
    cv.save("fig5_full")


if __name__ == "__main__":
    main()
