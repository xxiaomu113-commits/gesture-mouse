from pathlib import Path
import csv
import shutil

from PIL import Image, ImageChops, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source_evidence"
DATASET = "https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p"
IPN_RGB = "https://gibranbenitez.github.io/IPN_Hand/images/rgb.gif"
IPN_SEG = "https://gibranbenitez.github.io/IPN_Hand/images/seg.gif"

# Vertices traced on magnified screenshots of the actual RGB pixels, expressed relative to a grid origin.
TRACES = [
    ("2_3548", "fist", (250,265), [(16,43),(18,34),(20,29),(20,23),(24,19),(30,16),(37,13),(45,14),(52,17),(59,22),(66,26),(70,31),(70,37),(68,44),(66,52),(68,58),(71,61),(61,66),(47,72),(36,74),(32,68),(29,63),(22,57),(17,51)], "拳缘沿弯曲手指和手掌；靠衣袖处截断；图像略模糊"),
    ("2_3549", "fist", (220,165), [(20,44),(18,39),(17,34),(20,30),(26,27),(34,27),(43,27),(50,27),(56,28),(61,31),(63,35),(62,40),(62,48),(63,55),(64,63),(60,65),(51,66),(44,69),(37,72),(33,68),(25,61),(20,56),(19,51)], "拳缘和拇指外侧可见；沿手腕褶皱截断"),
    ("7_12381", "one", (150,235), [(35,93),(34,83),(37,77),(42,73),(47,68),(48,55),(47,38),(47,24),(48,16),(50,12),(53,11),(57,13),(59,18),(59,33),(59,48),(62,52),(66,57),(69,62),(76,64),(79,67),(85,68),(90,71),(94,77),(98,87),(98,100),(98,113),(95,120),(88,124),(80,127),(72,127),(65,126),(61,121),(57,118),(49,115),(42,109),(37,102)], "食指尖完整，其余手指收起；腕口为清楚的截断位置"),
    ("7_12382", "one", (295,68), [(17,88),(16,78),(17,67),(16,59),(15,47),(16,36),(16,25),(17,17),(19,10),(22,7),(25,7),(28,10),(29,15),(28,28),(28,41),(29,53),(34,55),(38,54),(44,55),(48,59),(52,60),(57,60),(62,63),(66,64),(71,68),(76,72),(80,80),(81,91),(80,103),(78,113),(77,120),(67,122),(54,124),(43,126),(35,125),(31,119),(26,113),(21,105),(18,98)], "食指尖完整；运动模糊与手腕边界使局部位置约有数像素不确定性"),
    ("9_15927", "peace", (225,27), [(26,86),(23,83),(20,78),(20,73),(24,70),(31,69),(36,69),(38,65),(33,56),(28,45),(23,34),(18,24),(18,19),(20,16),(24,17),(28,21),(36,35),(45,50),(52,56),(56,57),(59,50),(61,39),(63,28),(65,20),(66,15),(69,13),(73,15),(74,20),(73,31),(71,47),(69,66),(70,82),(70,98),(70,111),(68,122),(66,127),(54,129),(42,129),(32,127),(28,123),(29,116),(27,108),(25,97)], "两指尖完整，V 缝连通背景；折叠手指自遮挡，只按外缘描绘"),
    ("8_14159", "palm", (495,85), [(46,144),(39,140),(30,135),(22,131),(14,127),(8,122),(8,118),(11,115),(17,115),(27,118),(39,123),(48,127),(55,127),(59,122),(61,113),(60,105),(56,95),(51,83),(46,70),(42,57),(40,50),(41,45),(44,43),(48,44),(52,49),(57,61),(63,78),(69,87),(73,92),(76,92),(77,87),(76,70),(75,52),(75,35),(76,29),(79,25),(83,25),(86,29),(89,38),(90,56),(92,78),(93,89),(95,92),(100,91),(100,81),(99,67),(99,54),(99,43),(101,34),(104,31),(108,32),(111,37),(112,52),(112,65),(113,80),(114,93),(117,97),(123,97),(129,92),(135,84),(139,72),(143,62),(146,59),(151,60),(154,64),(153,71),(150,83),(147,93),(143,101),(139,108),(137,115),(134,128),(133,138),(130,148),(118,151),(101,152),(83,151),(68,149),(55,147)], "四个可见指间空隙均留背景；小指和背景高光交界略不清楚；腕界按掌根收窄处"),
]

def make_overlay(original, mask):
    edge = ImageChops.subtract(mask, mask.filter(ImageFilter.MinFilter(3)))
    tinted = Image.blend(original, Image.new("RGB", original.size, "#10de83"), 0.24)
    overlay = Image.composite(tinted, original, mask)
    overlay.paste("#33ffc0", mask=edge)
    return overlay

rows = []
for key, gesture, (left, top), vertices, check in TRACES:
    index = key.split("_")[1]
    sample_id = f"hagrid_{index}"
    directory = ROOT / "samples" / sample_id
    directory.mkdir(parents=True, exist_ok=True)
    source_file = SOURCE / f"hagrid_{key}.jpg"
    original_name = "rgb.jpg"
    shutil.copyfile(source_file, directory / original_name)
    with Image.open(source_file) as source:
        original = source.convert("RGB")
    mask = Image.new("L", original.size)
    ImageDraw.Draw(mask).polygon([(left + x, top + y) for x,y in vertices], fill=255)
    mask.save(directory / "mask.png")
    make_overlay(original, mask).save(directory / "overlay.png")
    relative = f"samples/{sample_id}"
    rows.append([sample_id, gesture, DATASET, f"default/train row {index}", "",
                 f"{relative}/{original_name}", f"{relative}/mask.png", f"{relative}/overlay.png",
                 "visual_trace_assistant", "助手逐点描边；待人工复核", check])

for index in (3, 4):
    sample_id = f"ipn_preview_{index:02d}"
    relative = f"samples/{sample_id}"
    rows.append([sample_id, "palm", IPN_RGB, f"GIF frame {index} (zero-based)", "ipn_public_preview_clip",
                 f"{relative}/rgb.png", f"{relative}/mask.png", f"{relative}/overlay.png", "auto_unreviewed",
                 "官方自动二值掩码；助手已看叠加图；待人工复核",
                 "五指及指缝整体可见；低分辨率，部分指缘和腕界有偏差；与另一预览帧同源；不计正式验收。"+IPN_SEG])

with (ROOT / "samples.csv").open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["sample_id","gesture","source_url","source_id","group_id","rgb","mask","overlay","mask_origin","review_status","boundary_check"])
    writer.writerows(rows)
