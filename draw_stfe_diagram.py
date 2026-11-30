"""Generates a diagram illustrating the parallel dual-path STFE architecture."""
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def draw_stfe_diagram(save_path: str = "stfe_architecture.png"):
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.axis("off")

    # Colors
    c_input = "#E3F2FD"
    c_ts = "#E8F5E9"
    c_st = "#FFF3E0"
    c_pe = "#F3E5F5"
    c_fuse = "#FFEBEE"
    c_text = "#212121"

    def draw_box(x, y, w, h, text, color, border="#424242", fontsize=10, bold=False):
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.2",
            fc=color, ec=border, lw=1.5
        )
        ax.add_patch(rect)
        weight = "bold" if bold else "normal"
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=c_text, fontsize=fontsize, weight=weight)

    def draw_arrow(x1, y1, x2, y2, label=""):
        ax.annotate(
            label, xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(facecolor="#424242", edgecolor="#424242", width=1.5, headwidth=7),
            ha="center", va="center", fontsize=8, color="#616161"
        )

    # Title
    ax.text(7, 9.6, "Spatio-Temporal Feature Extraction (STFE) Architecture (Section 3.3, Figure 2)",
            ha="center", va="center", fontsize=14, weight="bold")

    # Common Input
    draw_box(4.5, 8.4, 5.0, 0.7, "Input Time Series Window X: (B, L, N)\n[SMD: B x 16 x 38]", c_input, bold=True)

    # Branch arrows
    draw_arrow(6.0, 8.4, 3.5, 7.5, "Temporal-Spatial Path")
    draw_arrow(8.0, 8.4, 10.5, 7.5, "Spatial-Temporal Path")

    # ================= LEFT PATHWAY: TS =================
    # Box 1: Linear Embedding + PE
    draw_box(1.0, 6.7, 5.0, 0.8, "1. Embedding (N -> D_model) + PE\nShape: (B, L, D_model) = (B, 16, 64)", c_pe)
    draw_arrow(3.5, 6.7, 3.5, 5.8)

    # Box 2: Temporal Transformer
    draw_box(1.0, 5.0, 5.0, 0.8, "2. Temporal Transformer (H Layers)\nSelf-Attention along Time L=16 (Heads=16)\nShape: (B, L, D_model) = (B, 16, 64)", c_ts)
    draw_arrow(3.5, 5.0, 3.5, 4.1)

    # Box 3: Transpose + PE
    draw_box(1.0, 3.3, 5.0, 0.8, "3. Transposition + Spatial PE (w/o Embed)\nShape: (B, D_model, L) = (B, 64, 16)", c_pe)
    draw_arrow(3.5, 3.3, 3.5, 2.4)

    # Box 4: Spatial Transformer
    draw_box(1.0, 1.6, 5.0, 0.8, "4. Spatial Transformer (H Layers)\nSelf-Attention along Channels D_model=64\nShape: (B, D_model, L) = (B, 64, 16)", c_ts)
    draw_arrow(3.5, 1.6, 3.5, 0.7)

    # Output TS
    draw_box(1.0, 0.0, 5.0, 0.7, "Output X_TS (Transposed back):\nShape: (B, L, D_model) = (B, 16, 64)", c_ts, bold=True)

    # ================= RIGHT PATHWAY: ST =================
    # Box 1: Transpose + Spatial PE (w/o Embedding)
    draw_box(8.0, 6.7, 5.0, 0.8, "1. Transposition + Spatial PE (w/o Embed)\nShape: (B, N, L) = (B, 38, 16)", c_pe)
    draw_arrow(10.5, 6.7, 10.5, 5.8)

    # Box 2: Spatial Transformer
    draw_box(8.0, 5.0, 5.0, 0.8, "2. Spatial Transformer (H Layers)\nSelf-Attention along Sensors N=38\nShape: (B, N, L) = (B, 38, 16)", c_st)
    draw_arrow(10.5, 5.0, 10.5, 4.1)

    # Box 3: Transpose back + Linear Embedding + Temporal PE
    draw_box(8.0, 3.3, 5.0, 0.8, "3. Transpose (B, L, N) -> Embed (N -> D_model) + PE\nShape: (B, L, D_model) = (B, 16, 64)", c_pe)
    draw_arrow(10.5, 3.3, 10.5, 2.4)

    # Box 4: Temporal Transformer
    draw_box(8.0, 1.6, 5.0, 0.8, "4. Temporal Transformer (H Layers)\nSelf-Attention along Time L=16 (Heads=16)\nShape: (B, L, D_model) = (B, 16, 64)", c_st)
    draw_arrow(10.5, 1.6, 10.5, 0.7)

    # Output ST
    draw_box(8.0, 0.0, 5.0, 0.7, "Output X_ST_OUT:\nShape: (B, L, D_model) = (B, 16, 64)", c_st, bold=True)

    # ================= FUSION =================
    # Final Fusion arrows
    draw_arrow(3.5, 0.0, 6.0, -1.0)
    draw_arrow(10.5, 0.0, 8.0, -1.0)

    # Fusion Box
    draw_box(3.5, -2.0, 7.0, 1.0, "Feature Fusion: Concatenate [X_TS, X_ST_OUT] -> Linear(2*D_model, 2*D_model)\nFinal Output Z: (B, L, 2*D_model) = [B, 16, 128]", c_fuse, bold=True)

    ax.set_xlim(-0.5, 14.5)
    ax.set_ylim(-2.5, 10.2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"STFE architecture diagram saved to {save_path}")


if __name__ == "__main__":
    draw_stfe_diagram()
