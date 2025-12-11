original_tree_points = [
    (0, 0.8),
    (0.125, 0.5),
    (0.0625, 0.5),
    (0.2, 0.25),
    (0.1, 0.25),
    (0.35, 0),
    (0.075, 0),
    (0.075, -0.2),
    (-0.075, -0.2),
    (-0.075, 0),
    (-0.35, 0),
    (-0.1, 0.25),
    (-0.2, 0.25),
    (-0.0625, 0.5),
    (-0.125, 0.5),
]

# 縦20mm, 横14mmに拡大
scale = 20
tree_points = [(x * scale, y * scale) for x, y in original_tree_points]

x_origin = 10
y_origin = 7
x_offset = 17
y_offset = 23
page_w = 300
page_h = 300

def gen_path(x0, y0):
    coords = [f"{(x + x0):.3f},{(y + y0):.3f}" for x, y in tree_points]
    return "M " + " L ".join(coords) + " Z"

lines = []
lines.append(
    f'<svg xmlns="http://www.w3.org/2000/svg" '
    f'width="{page_w}mm" height="{page_h}mm" '
    f'viewBox="0 0 {page_w:.3f} {page_h:.3f}">'
)
# Anymany用：赤線・塗りなし
lines.append('<g fill="none" stroke="red" stroke-width="0.1">')

# 12 x 17 = 204本 (予備4本含む)
for row in range(12):
    for col in range(17):
        ox = x_origin + col * x_offset
        oy = y_origin + row * y_offset
        d = gen_path(ox, oy)
        lines.append(f'  <path d="{d}" />')

lines.append("</g>")
lines.append("</svg>")

with open("tree.svg", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
