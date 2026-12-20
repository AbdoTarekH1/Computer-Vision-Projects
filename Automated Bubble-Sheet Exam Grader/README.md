# Automated Bubble-Sheet Exam Grader

> A fast, accurate Computer Vision and Optical Mark Recognition (OMR) system designed to automatically scan, align, grade, and analyze multiple-choice bubble-sheet exams.

## 📖 Project Description

The **Automated Bubble-Sheet Exam Grader** automates the tedious and error-prone process of manually grading paper-based multiple-choice exams. Using image processing techniques, the system takes scanned sheets or smartphone photos, corrects perspective distortion, isolates the answer grid, detects filled bubbles, and compares them against an answer key to generate instant, accurate scores and visual feedback.

**Core Requirements Met:**
* **Document Detection & Alignment:** Automatically detects the boundaries of the bubble sheet and applies a perspective warp to achieve a top-down, flat view.
* **Bubble Detection & Extraction:** Segments individual answer bubbles and calculates pixel density/intensity to determine marked responses.
* **Automated Grading:** Compares detected answers against a predefined answer key to compute total scores and percentages.
* **Visual Output:** Annotates the graded sheet with color-coded feedback (green for correct answers, red for incorrect answers, and highlighting the correct option when missed).

## 🛠️ Tech Stack

* **Language:** Python 3.x
* **Computer Vision:** OpenCV (`cv2`), NumPy
* **Utilities & Processing:** imutils, scikit-image / PIL (adjust as needed)
* **Data Export & Reporting:** Pandas / CSV / Matplotlib (adjust as needed)

## 🚧 Challenges & How I Overcame Them

Building a reliable Optical Mark Recognition (OMR) pipeline meant handling unpredictable real-world image conditions. Here are the key challenges I faced and how I solved them:

### 1. Skewed Angles and Perspective Distortion
* **The Challenge:** Photos taken by hand are rarely perfectly flat or aligned. Tilted angles, rotations, and varying camera distances caused fixed-coordinate grid extraction to fail.
* **The Solution:** I implemented edge detection (Canny) followed by contour approximation to locate the four corners of the answer sheet. Using OpenCV's four-point perspective transform (`getPerspectiveTransform` and `warpPerspective`), the sheet is dynamically straightened into a standardized top-down view before grading begins.

### 2. Uneven Lighting, Shadows, and Paper Glare
* **The Challenge:** Simple global thresholding failed when shadows fell across part of the page or when lighting was uneven, causing blank bubbles in dark areas to be misread as filled.
* **The Solution:** I transitioned from global thresholding to **Adaptive Gaussian Thresholding** combined with morphological operations (blurring and erosion/dilation). This normalized local contrast across the entire sheet, making bubble detection robust under varying lighting conditions.

### 3. Double-Marked, Faintly Filled, or Erased Bubbles
* **The Challenge:** Students sometimes erase answers imperfectly, fill bubbles lightly, or accidentally mark two options for a single question, which can lead to false positives or inaccurate grading.
* **The Solution:** Instead of relying on a simple binary check, I measured the non-zero pixel ratio inside each masked bubble contour and sorted them by fill density. I established dual thresholds: a minimum threshold to avoid reading blank/lightly erased sheets as marked, and a secondary check to flag questions with multiple heavily filled bubbles as invalid/multiple-choice errors.

## 🚀 Going Beyond the Requirements (Extras)

To make the grader practical for real-world classroom use and go beyond the baseline project requirements, I added the following features:

* **Visual Feedback Overlay:** Automatically generates an annotated copy of the original student exam sheet showing green circles for correct answers, red for wrong selections, and the final score/percentage stamped directly on the image.
* **Batch Processing Mode:** Added support for processing an entire folder of student exam images at once, saving hours of individual manual uploads.
* **Automated Score Export (CSV/Excel):** Compiles all students' results, individual question breakdowns, and final grades into a structured spreadsheet for easy import into gradebooks.
* **Student ID / Roll Number Recognition:** Extended the OMR logic to read gridded student ID numbers so graded sheets are automatically matched to the right student.
* **Invalid / Multiple-Mark Flagging:** Automatically detects and flags ambiguous rows (e.g., two bubbles filled for one question) instead of silently assigning a wrong guess.

## 📊 Results & Impact

* **Grading Accuracy:** Achieved high reliability (e.g., **95%–99%+ accuracy**) across clearly marked sheets under normal and moderately shadowed lighting conditions.
* **Processing Speed:** Capable of aligning, grading, and annotating an exam sheet in **under 0.5–1 second per sheet**—dramatically faster than manual grading.
* **Robustness:** Successfully handled slight rotations, perspective skew, and minor background clutter without requiring a flatbed scanner.
* **Key Takeaway:** Gained hands-on experience designing a full end-to-end Computer Vision pipeline—from preprocessing and geometric transformations to threshold tuning and automated error handling.

## ⚙️ Installation & Setup

To run this project locally:

```bash
# 1. Clone the repository
git clone https://github.com/[your-username]/automated-bubble-sheet-grader.git

# 2. Navigate into the project directory
cd automated-bubble-sheet-grader

# 3. Install required dependencies
pip install -r requirements.txt

# 4. Run the grader
python main.py --image path/to/exam_sheet.jpg --key path/to/answer_key.json
```

## 📬 Contact

* **Author:** [Your Name]
* **GitHub:** [Your GitHub Profile URL]
* **LinkedIn:** [Your LinkedIn URL]
