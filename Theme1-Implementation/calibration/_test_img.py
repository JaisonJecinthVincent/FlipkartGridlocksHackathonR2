"""Test SUMO image loading with absolute paths."""
import sys, os, xml.etree.ElementTree as ET
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from calibration.sumo_runner import SUMO_NETS
from calibration.corridors import ARTERIAL_3L

cor = dict(ARTERIAL_3L)
cor["net_file"] = SUMO_NETS / "arterial_3l.net.xml"
IMG_DIR = str(SUMO_NETS).replace("\\", "/")

# Make a test copy with absolute image paths
import shutil
src = SUMO_NETS / "arterial_3l.rou.xml"
dst = SUMO_NETS / "arterial_3l_test.rou.xml"
shutil.copy(src, dst)

tree = ET.parse(dst)
root = tree.getroot()
for vt in root.findall("vType"):
    img = vt.get("imgFile")
    if img:
        vt.set("imgFile", f"{IMG_DIR}/{img}")
tree.write(dst, xml_declaration=True)
print(f"Written: {dst}")

# Write matching config
cfg = SUMO_NETS / "arterial_3l_test.sumocfg"
with open(cfg, "w") as f:
    f.write('<?xml version="1.0"?>\n<configuration>\n  <input>\n')
    f.write(f'    <net-file value="{cor["net_file"]}"/>\n')
    f.write(f'    <route-files value="{dst}"/>\n')
    f.write('  </input>\n  <time><begin value="0"/><end value="10"/></time>\n</configuration>\n')

print(f"Written: {cfg}")
print("Run: sumo-gui -c", cfg)
print("Done")
