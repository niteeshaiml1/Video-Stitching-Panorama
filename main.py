import cv2
import numpy as np
import time
import sys
import os

# ============================================================================
# SECTION 0 – PARAMETERS
# ============================================================================

LEFT_VIDEO  = os.path.join("input", "left.mp4")
RIGHT_VIDEO = os.path.join("input", "right.mp4")
OUTPUT_VIDEO = "stitched_output.mp4"

HOMO_FRAME = 700
PROCESS_SCALE = 0.5
SEAM_FEATHER_WIDTH = 40
RESIZE_DISPLAY = 0.85

# --- TACTICAL CROP ---
CROP_TOP_PCT = 0.12     # Crop top 12% to remove ceiling parallax and black wedge
CROP_BOTTOM_PCT = 0.08  # Crop bottom 8% to remove floor black wedge

# --- BENCHMARK TOGGLE ---
SHOW_FPS_BENCHMARK = True  # Set to False to hide the text again

# ============================================================================
# SECTION 1 – OPEN CAPTURES AND CHECK FILES
# ============================================================================

print("\n" + "="*65)
print("  BDL PANORAMIC STITCHER — STARTING")
print("="*65)

for path in [LEFT_VIDEO, RIGHT_VIDEO]:
    if not os.path.exists(path):
        sys.exit(f"[ERROR] File not found: {path}\n"
                 f"  Make sure '{path}' is in the same folder as this script.")

cap_left  = cv2.VideoCapture(LEFT_VIDEO)
cap_right = cv2.VideoCapture(RIGHT_VIDEO)

fps_l  = cap_left.get(cv2.CAP_PROP_FPS)
fps_r  = cap_right.get(cv2.CAP_PROP_FPS)
nfr_l  = int(cap_left.get(cv2.CAP_PROP_FRAME_COUNT))
nfr_r  = int(cap_right.get(cv2.CAP_PROP_FRAME_COUNT))
W_raw  = int(cap_left.get(cv2.CAP_PROP_FRAME_WIDTH))
H_raw  = int(cap_left.get(cv2.CAP_PROP_FRAME_HEIGHT))

W = int(W_raw * PROCESS_SCALE)
H = int(H_raw * PROCESS_SCALE)

print(f"\n  LEFT   {LEFT_VIDEO:<16}  {W_raw}x{H_raw}  {fps_l:.0f}fps  {nfr_l} frames")
print(f"  RIGHT  {RIGHT_VIDEO:<16}  {W_raw}x{H_raw}  {fps_r:.0f}fps  {nfr_r} frames")

# ============================================================================
# SECTION 2 – COMPUTE HOMOGRAPHY FROM HOMO_FRAME
# ============================================================================
print(f"\n  [Stage 2] Computing homography from frame {HOMO_FRAME} ...")

def read_scaled(cap, frame_no):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ok, f = cap.read()
    if not ok:
        return None
    return cv2.resize(f, (W, H))

homo_l = read_scaled(cap_left,  HOMO_FRAME)
homo_r = read_scaled(cap_right, HOMO_FRAME)

if homo_l is None or homo_r is None:
    sys.exit(f"[ERROR] Could not read frame {HOMO_FRAME}. Check HOMO_FRAME.")

gray_l = cv2.cvtColor(homo_l, cv2.COLOR_BGR2GRAY)
gray_r = cv2.cvtColor(homo_r, cv2.COLOR_BGR2GRAY)

sift    = cv2.SIFT_create(nfeatures=5000)
kp_l, des_l = sift.detectAndCompute(gray_l, None)
kp_r, des_r = sift.detectAndCompute(gray_r, None)

bf      = cv2.BFMatcher(cv2.NORM_L2)
matches = bf.knnMatch(des_l, des_r, k=2)
good    = [m for m, n in matches if m.distance < 0.70 * n.distance]

pts_l = np.float32([kp_l[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
pts_r = np.float32([kp_r[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

H_raw_mat, ransac_mask = cv2.findHomography(
    pts_r, pts_l, cv2.RANSAC, 4.0, maxIters=5000, confidence=0.9995)

if H_raw_mat is None:
    sys.exit("[ERROR] findHomography failed. Check video content.")

# ============================================================================
# SECTION 3 – COMPUTE CANVAS SIZE AND TRANSLATE H
# ============================================================================
corners  = np.float32([[0,0],[W,0],[W,H],[0,H]]).reshape(-1,1,2)
wc       = cv2.perspectiveTransform(corners, H_raw_mat)
all_x    = np.concatenate([[0, W], wc[:,0,0]])
all_y    = np.concatenate([[0, H], wc[:,0,1]])

TX = int(-min(0, all_x.min()))
TY = int(-min(0, all_y.min()))
CW = int(all_x.max() + TX) + 10
CH = int(all_y.max() + TY) + 10

T_mat  = np.array([[1,0,TX],[0,1,TY],[0,0,1]], dtype=np.float64)
H_canvas = T_mat @ H_raw_mat

# ============================================================================
# SECTION 4 – FIND THE OPTIMAL SEAM COLUMN (NCC)
# ============================================================================
print(f"\n  [Stage 4] Finding optimal seam column ...")

warped_ref = cv2.warpPerspective(homo_r, H_canvas, (CW, CH))
left_canvas_ref = np.zeros((CH, CW, 3), np.uint8)
left_canvas_ref[TY:TY+H, TX:TX+W] = homo_l

right_cols = np.where((warped_ref[:,:,0] > 5).any(axis=0))[0]
RX0 = int(right_cols[0]) if len(right_cols) else TX+W//2
LEFT_END = TX + W

gl_ref = cv2.cvtColor(left_canvas_ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
gr_ref = cv2.cvtColor(warped_ref,      cv2.COLOR_BGR2GRAY).astype(np.float32)
valid  = warped_ref[:,:,0] > 5

SEAM_X   = (RX0 + LEFT_END) // 2
best_ncc = -2.0
STRIP    = 10

for x in range(RX0 + 20, LEFT_END - 20, 5):
    x0, x1 = x - STRIP, x + STRIP
    sl = gl_ref[:, x0:x1].flatten()
    sr = gr_ref[:, x0:x1].flatten()
    vm = valid[:,   x0:x1].flatten()
    if vm.sum() < 50:
        continue
    ncc = float(np.corrcoef(sl[vm], sr[vm])[0,1])
    if ncc > best_ncc:
        best_ncc, SEAM_X = ncc, x

print(f"     Seam at: x={SEAM_X}")

# ============================================================================
# SECTION 5 – PRE-COMPUTE FAST BLEND MASKS
# ============================================================================
lo = SEAM_X - SEAM_FEATHER_WIDTH // 2
hi = SEAM_X + SEAM_FEATHER_WIDTH // 2
band_w = hi - lo

# We only create a float mask for the tiny feather band! (Huge Speedup)
alpha_1d = np.linspace(1.0, 0.0, band_w, dtype=np.float32)
alpha_band = np.tile(alpha_1d, (CH, 1))
alpha_band_3ch = np.dstack([alpha_band] * 3)
inv_alpha_band_3ch = 1.0 - alpha_band_3ch

# ============================================================================
# SECTION 6 – AUTOMATIC EXPOSURE COMPENSATION
# ============================================================================
print(f"\n  [Stage 5] Computing exposure/colour gain compensation ...")
ov_mask = valid.copy()
ov_mask[:, :lo]  = False
ov_mask[:, hi:]  = False
ov_mask[:, :RX0] = False

EXPOSURE_GAINS = np.ones(3, dtype=np.float32)
if ov_mask.sum() > 200:
    for ch in range(3):
        lm = left_canvas_ref[:,:,ch][ov_mask].astype(np.float32).mean()
        rm = warped_ref[:,     :,ch][ov_mask].astype(np.float32).mean()
        EXPOSURE_GAINS[ch] = np.clip(lm / max(rm, 1.0), 0.5, 2.0)

# ============================================================================
# SECTION 7 – FAST REAL-TIME LOOP
# ============================================================================
cap_left.set(cv2.CAP_PROP_POS_FRAMES,  0)
cap_right.set(cv2.CAP_PROP_POS_FRAMES, 0)

# Pre-calculate final crop dimensions to remove black wedges
CROP_Y1 = int(CH * CROP_TOP_PCT)
CROP_Y2 = int(CH * (1.0 - CROP_BOTTOM_PCT))
FINAL_H = CROP_Y2 - CROP_Y1
FINAL_W = CW - 15  # Shave off the far right black padding

WINDOW = "BDL Panoramic View  —  Press Q to quit"
cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
disp_w = int(FINAL_W * RESIZE_DISPLAY)
disp_h = int(FINAL_H * RESIZE_DISPLAY)
cv2.resizeWindow(WINDOW, disp_w, disp_h)

print(f"\n  [Stage 6] High-Speed Real-time stitching loop started.")
print(f"     Press Q or ESC in the video window to quit.\n")
print("-"*65)

# Calculate target frame delay to maintain smooth video pacing
target_frame_time_ms = 1000.0 / (fps_l if fps_l > 0 else 30.0)

# Initialize Video Writer to save the output
fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec for .mp4 format
out_writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, (fps_l if fps_l > 0 else 30.0), (FINAL_W, FINAL_H))
print(f"  [INFO] Recording output video to: {OUTPUT_VIDEO}")

# Preallocate a master canvas
canvas = np.zeros((CH, CW, 3), dtype=np.uint8)

# FPS History list to create a smooth rolling average
fps_history = []

while True:
    t0 = time.perf_counter()

    ret_l, fl_raw = cap_left.read()
    ret_r, fr_raw = cap_right.read()

    if not ret_l or not ret_r:
        cap_left.set(cv2.CAP_PROP_POS_FRAMES,  0)
        cap_right.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    # Resize
    fl = cv2.resize(fl_raw, (W, H))
    fr = cv2.resize(fr_raw, (W, H))

    # Apply exposure correction
    fr_cc = np.clip(fr.astype(np.float32) * EXPOSURE_GAINS, 0, 255).astype(np.uint8)

    # Warp
    warped_r = cv2.warpPerspective(
        fr_cc, H_canvas, (CW, CH),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0))

    # --- SURGICAL HARDWARE SLICING (HUGE SPEEDUP) ---
    canvas[:] = 0 
    
    # 1. Pure Left Camera (Instant Memory Copy)
    canvas[TY:TY+H, TX:TX+W] = fl
    
    # 2. Pure Right Camera (Instant Memory Copy)
    valid_r = (warped_r[:, hi:].sum(axis=2) > 0)
    canvas[:, hi:][valid_r] = warped_r[:, hi:][valid_r]

    # 3. Blended Overlap Band (Float math is restricted ONLY to this tiny 40px strip)
    l_band = canvas[:, lo:hi].astype(np.float32)
    r_band = warped_r[:, lo:hi].astype(np.float32)
    
    blended = (l_band * alpha_band_3ch + r_band * inv_alpha_band_3ch).astype(np.uint8)
    
    # Prevent right-frame black borders from darkening the left frame
    r_black = (np.sum(warped_r[:, lo:hi], axis=2) == 0)
    blended[r_black] = canvas[:, lo:hi][r_black]
    
    canvas[:, lo:hi] = blended
    
    # --- TACTICAL AUTO-CROP ---
    # Slices off the top and bottom black triangles caused by camera rotation
    final_canvas = canvas[CROP_Y1:CROP_Y2, :FINAL_W]
    
    # --- CALCULATE BENCHMARK ---
    raw_process_time_ms = (time.perf_counter() - t0) * 1000.0
    fps_history.append(raw_process_time_ms)
    
    # Keep rolling average of last 30 frames
    if len(fps_history) > 30:
        fps_history.pop(0)
        
    avg_process_ms = sum(fps_history) / len(fps_history)
    max_possible_fps = 1000.0 / avg_process_ms if avg_process_ms > 0 else 0.0
    
    # Draw Professional Benchmark Overlay
    if SHOW_FPS_BENCHMARK:
        text = f"BDL BENCHMARK | Render Time: {avg_process_ms:.1f} ms | Potential Max Speed: {max_possible_fps:.0f} FPS"
        # Draw black outline for visibility
        cv2.putText(final_canvas, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
        # Draw green text
        cv2.putText(final_canvas, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Write the completed stitched frame to the video file
    out_writer.write(final_canvas)

    # Display Clean Output
    cv2.imshow(WINDOW, final_canvas)

    # Smooth pacing to prevent lag/stuttering (calculates total time including text drawing)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    wait_time = max(1, int(target_frame_time_ms - elapsed_ms))
    
    if cv2.waitKey(wait_time) & 0xFF in (ord('q'), ord('Q'), 27):
        break

# ============================================================================
# SECTION 8 – CLEANUP
# ============================================================================
cap_left.release()
cap_right.release()
out_writer.release()
cv2.destroyAllWindows()
print(f"\n  Done. Output safely saved to {OUTPUT_VIDEO}. System shut down.\n" + "="*65)