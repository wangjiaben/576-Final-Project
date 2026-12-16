import sys
import pandas as pd

from PIL import Image, ImageDraw, ImageFont

table, crops, stem, query = sys.argv[1:5]
df = pd.read_csv(table).query(query)
if "score" in df:
    df = df.sort_values("score", ascending=False)
df = df.head(int(sys.argv[5]) if len(sys.argv) > 5 else len(df)).reset_index(drop=True)

TILE, PER_SHEET = 384, 16
font = ImageFont.truetype("arial.ttf", 30)
for s in range(0, len(df), PER_SHEET):
    sheet = Image.new("RGB", (4 * TILE, 4 * TILE), "white")
    draw = ImageDraw.Draw(sheet)
    for k, path in enumerate(df["path"][s:s + PER_SHEET]):
        x, y = k % 4 * TILE, k // 4 * TILE
        sheet.paste(Image.open(f"{crops}/{path}").convert("RGB").resize((TILE - 4, TILE - 4)), (x + 2, y + 2))
        draw.text((x + 10, y + 6), str(s + k), fill="yellow", font=font, stroke_width=3, stroke_fill="black")
    sheet.save(f"{stem}_{s // PER_SHEET:02d}.jpg", quality=90)

df.rename_axis("tile").to_csv(f"{stem}.csv")
print(len(df), "crops on", -(-len(df) // PER_SHEET), "sheets")
