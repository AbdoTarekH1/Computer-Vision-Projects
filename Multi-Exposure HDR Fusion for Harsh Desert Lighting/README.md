# Multi-Exposure HDR Fusion for Harsh Desert Lighting

## Project Description

Outdoor Egyptian scenes often combine blinding sun and deep shadow in one frame. A single 8-bit photo cannot hold both: the sky clips to white or the shadows turn black.

This project merges a bracket of 3–5 exposures into one High Dynamic Range (HDR) radiance map, then tone-maps it back to a displayable 8-bit image. It is built with **Python** and **OpenCV** in **Google Colab**.

```
capture bracket → align → detect ghosts → linearize → weighted merge → tone-map → evaluate
```

## Beyond the Requirements

The brief asked for linearization, a weighted merge and tone mapping, with ghost removal as a stretch goal. Ghost removal is implemented, and these were added:

| Addition | Purpose |
|---|---|
| Exposure-compensated ECC alignment | Corrects shift and rotation in handheld shots |
| Debevec camera response estimation | Compared against the standard sRGB curve |
| Noise-aware weighting experiment | Compared against a plain hat weight |
| Global Reinhard and local bilateral tone mappers | Written for this project |
| Drago, Mantiuk and Mertens comparison | OpenCV methods as references |
| Quantitative evaluation | Clipping, entropy, local contrast and radiance error |
| Synthetic desert scene | Provides a known ground truth for testing |
| EXIF reading | Takes shutter time and ISO from the photos |

## Challenges and How I Faced Them

**1. Alignment failed on very bright and very dark frames.**
OpenCV's `AlignMTB` reported shifts of up to 63 pixels on a scene where the camera had not moved. I replaced it with ECC alignment: the darker frame is first scaled to simulate the brighter exposure, then the two are aligned. On the synthetic bracket the estimated shifts stayed below 1 pixel, and it also reduced the error on frames that I deliberately shifted and rotated.

**2. A moving person left ghosts in the merged image.**
I compared each frame's radiance with the middle exposure and excluded pixels that disagreed strongly. Error in the moving region fell from 1.13 to 0.08 stops. Faint traces are still visible.

**3. Noise-aware weighting made results worse.**
Giving longer exposures more weight should reduce noise in theory, but the error rose from 0.10 to 0.17 stops. I kept the plain hat weight as the default. The exact cause has not been tested.

**4. Camera response estimation was less accurate than the sRGB formula.**
Debevec gave 0.75 stops of error against 0.10 for sRGB. The simulated camera uses exactly the sRGB curve, which favours the formula, so this needs to be tested again on real photos.

**5. OpenCV could not draw text on the floating-point scene.**
In OpenCV 5.0, `putText` required an 8-bit image. I drew the text on an 8-bit mask and used the mask to set the radiance values.

## Results

These results come from the **synthetic scene** (5 exposures from 1/1000 s to 1/4 s, with a walking person). Results on real photos are not included yet.

### Radiance error against ground truth

Lower is better. Values are in stops.

| Method | All pixels | Moving region |
|---|---|---|
| sRGB, no ghost removal | 0.27 | 1.13 |
| **sRGB with ghost removal** | **0.10** | **0.08** |
| sRGB, ghost removal, noise-aware weight | 0.17 | 0.41 |
| Debevec with ghost removal | 0.75 | 0.97 |

### Image quality

| Image | Crushed % | Blown % | Entropy | Local contrast |
|---|---|---|---|---|
| Middle exposure | 0.00 | 41.55 | 3.86 | 6.06 |
| Reinhard (ours) | 4.88 | 0.81 | 5.25 | 3.90 |
| Local bilateral (ours) | 0.00 | 7.48 | 6.00 | 5.99 |
| Drago | 0.00 | 0.00 | 5.31 | 4.00 |
| Mantiuk | 0.00 | 0.81 | 5.09 | 3.04 |
| Mertens fusion | 5.26 | 0.01 | 6.28 | 5.51 |

- Every fused output lost far less highlight detail than the middle exposure.
- The local bilateral operator kept contrast and shadow detail, but left a light halo around the building.
- Global operators protected highlights but looked flatter.
- No method was best on every measure.

![Before and after](results/before_after.jpg)

## Limitations

- Alignment does not correct perspective or parallax.
- Motion cannot be detected where the reference frame is clipped.
- Synthetic results do not guarantee the same performance on real scenes.

## How to Run

1. Open `10_HDR_Fusion_Desert_Lighting.ipynb` in Google Colab.
2. For the demo, keep `USE_SYNTHETIC = True` and choose **Runtime → Run all**.
3. For your own photos, set `USE_SYNTHETIC = False`, run all cells and upload 3–5 JPEG exposures.

Capture tips: use a tripod if possible, lock ISO, focus and white balance, and change only the shutter speed.

## Future Work

- Test on self-captured Egyptian outdoor scenes
- Add perspective alignment and RAW input
- Improve ghost removal
