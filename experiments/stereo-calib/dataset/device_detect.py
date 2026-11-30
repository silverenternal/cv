import cv2
import numpy as np
from PIL import Image

# ===== 板子参数（A4 横向适配）=====
SQUARES_HORIZONTALLY = 11   # 横向格子数（列）
SQUARES_VERTICALLY   = 8    # 纵向格子数（行）
SQUARE_LENGTH  = 0.024      # 每格边长 24mm
MARKER_LENGTH  = 0.018      # ArUco 标记边长 18mm（约为格子的 0.75 倍）
ARUCO_DICT     = cv2.aruco.DICT_4X4_250

# 物理尺寸（mm）
board_w_mm = SQUARES_HORIZONTALLY * SQUARE_LENGTH * 1000  # 11*24 = 264mm
board_h_mm = SQUARES_VERTICALLY   * SQUARE_LENGTH  * 1000 # 8*24  = 192mm
print(f"板子物理尺寸: {board_w_mm:.0f} x {board_h_mm:.0f} mm  (A4 横向 297x210，含边距刚好)")

# 用 300 DPI 渲染成像素，保证打印清晰度
DPI = 300
w_px = int(round(board_w_mm / 25.4 * DPI))
h_px = int(round(board_h_mm / 25.4 * DPI))

# 生成 ChArUco 板
aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
board = cv2.aruco.CharucoBoard(
    (SQUARES_HORIZONTALLY, SQUARES_VERTICALLY),
    SQUARE_LENGTH, MARKER_LENGTH, aruco_dict
)
img = board.generateImage((w_px, h_px), marginSize=int(0.005 * DPI / 25.4 * 1000 // 10))
# 上面 margin 约 5mm，可按需调整；若报错 marginSize 不支持，去掉该参数即可

# 存成带 DPI 元数据的 PNG（打印时选“实际大小/100%”即可还原真实尺寸）
png_path = "charuco_board_A4.png"
pil = Image.fromarray(img)
pil.save(png_path, dpi=(DPI, DPI))
print(f"已保存: {png_path}  像素 {w_px}x{h_px} @ {DPI}DPI")

# 顺手存一份 PDF（PDF 自带物理尺寸，打印更稳）
try:
    pil.save("charuco_board_A4.pdf", resolution=DPI)
    print("已保存: charuco_board_A4.pdf")
except Exception as e:
    print("PDF 保存失败（不影响用 PNG）:", e)
