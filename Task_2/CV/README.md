# 🧠 Brain Tumor MRI Classification: Breaking the Custom CNN Ceiling

**Objective:** To build, train, and mathematically optimize a Convolutional Neural Network (CNN) from scratch to classify MRI scans into four categories: Glioma, Meningioma, Pituitary, and No Tumor. 
**Constraint:** *No pre-trained models or transfer learning allowed.*

---

## 🚀 The Architecture Journey & Phases

Building this model wasn't a straight line. We had to iterate, hit bottlenecks, and engineer our way out of them to find the absolute maximum performance ceiling for a custom network.

### Phase 1: The Baseline Model (80.87% Accuracy)
* **What we did:** Started with a standard, lightweight 3-layer CNN.
* **The Result:** It easily identified healthy brains ("No Tumor") but struggled heavily with the complex textures of tumors, frequently confusing Gliomas with Meningiomas. 

### Phase 2: Going Deeper (89.06% Accuracy)
* **What we did:** Expanded the network to 4 Convolutional blocks and introduced `BatchNormalization` and `Dropout` layers. 
* **The Result:** This stabilized the loss curve and stopped early overfitting, allowing the AI to extract much finer, microscopic cellular textures.

### Phase 3: Dynamic Callbacks (93.19% Accuracy)
* **What we did:** Added a 5th Convolutional block and handed control over to dynamic callbacks (`ReduceLROnPlateau` and `EarlyStopping`).
* **The Result:** Instead of blindly training, the AI learned to slow down its learning rate when it got stuck, taking microscopic mathematical steps to find the absolute minimum loss without overfitting. 

### Phase 4: The "Boss Fight" Final Model (93.44% Accuracy)
To squeeze out the final percentage points without breaking the "No Transfer Learning" rule, we introduced two advanced techniques:
1. **Smart Preprocessing:** Wrote a custom OpenCV pipeline (`crop_brain_contour`) to mathematically detect the skull and crop out useless black background space before feeding images to the GPU. 
2. **Custom Focal Loss:** Replaced standard cross-entropy with a custom Focal Loss formula. This forced the AI to stop being lazy with "easy" images and mathematically penalized it heavily for confusing tricky tumors. 

---

## 📊 Final Results & Metrics

The model was evaluated against completely unseen test data (1,600 images):
* **Overall Accuracy:** **93.44%** (The structural limit for a non-pretrained network!)
* **Glioma Precision:** **0.99** (The Focal loss practically eliminated false positives here).
* **Flawless Recall:** **1.00** recall on both 'No Tumor' and 'Pituitary' classes. It didn't miss a single healthy brain!

---

## 💡 Key Learnings

1. **The Transfer Learning Wall:** Medical imaging is incredibly complex. Pushing past ~94% on MRI scans practically requires supercomputer-trained models (like ResNet). Hitting 93.44% with a custom 5-block CNN proves we maxed out the feature-extraction limits of this architecture.
2. **Not All Loss is Equal:** Standard loss functions treat every image the same. Writing a custom Focal loss taught me how to manipulate the optimizer's attention to focus strictly on its weaknesses. 
3. **Data Quality > Model Depth:** Adding more layers eventually causes diminishing returns. Using OpenCV to auto-crop the images proved that cleaning the data is often more powerful than adding millions of new parameters.
4. **Environment Nuances:** Moving from a pure terminal to a Jupyter Notebook introduces software bottlenecks. (e.g., Animated progress bars and Python wrapper overheads can artificially double epoch times, even when the GPU is running perfectly!).

---

## 🛠️ Tech Stack
* **Deep Learning:** TensorFlow 2.x, Keras (Sequential API)
* **Computer Vision:** OpenCV (`cv2`)
* **Data Processing:** NumPy, Scikit-Learn
* **Visualization:** Matplotlib, Seaborn
