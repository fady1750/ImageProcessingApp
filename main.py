import sys
from PyQt5.QtWidgets import *
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap, QImage, QIcon
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

from utils import *

class ImageApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Image Processing Lab - From Scratch")
        self.resize(1400, 900)
        self.current_img = None

        # Professional Styling
        self.setStyleSheet("""
            QMainWindow { background-color: #f8f9fa; }
            QTabWidget::pane { border: 1px solid #ccc; border-radius: 5px; }
            QGroupBox { 
                font-weight: bold; 
                border: 2px solid #4CAF50; 
                border-radius: 8px; 
                margin-top: 12px; 
                padding: 10px;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 15px; padding: 0 5px; color: #2e7d32; }
            QPushButton { 
                background-color: #4CAF50; color: white; padding: 10px; 
                border: none; border-radius: 6px; font-weight: bold;
            }
            QPushButton:hover { background-color: #45a049; }
            QPushButton:pressed { background-color: #388e3c; }
            QLabel { font-size: 13px; }
            QSpinBox, QDoubleSpinBox, QComboBox { padding: 6px; border-radius: 4px; }
        """)

        self.init_ui()

    def init_ui(self):
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        self.tabs.addTab(self.create_load_tab(), "1. Load Image")
        self.tabs.addTab(self.create_noise_tab(), "2. Add Noise")
        self.tabs.addTab(self.create_spatial_filter_tab(), "3. Spatial Low-Pass")
        self.tabs.addTab(self.create_frequency_tab(), "4. Frequency Filters")
        self.tabs.addTab(self.create_edge_tab(), "5. Edge Detection")
        self.tabs.addTab(self.create_hist_tab(), "6. Histogram + CDF")
        self.tabs.addTab(self.create_equalization_tab(), "7. Equalization")
        self.tabs.addTab(self.create_threshold_tab(), "8. Norm + Threshold")
        self.tabs.addTab(self.create_color_tab(), "9. RGB Color Analysis")
        self.tabs.addTab(self.create_hybrid_tab(), "10. Hybrid Images")

        # Status Bar
        self.statusBar().showMessage("Ready - Load an image to begin")

    def show_image(self, label, np_img):
        if len(np_img.shape) == 2:
            h, w = np_img.shape
            qimg = QImage(np_img.data, w, h, w, QImage.Format_Grayscale8)
        else:
            h, w, ch = np_img.shape
            qimg = QImage(np_img.data, w, h, w*3, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(550, 550, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(pix)

    # ====================== TAB 1: LOAD ======================
    def create_load_tab(self):
        widget = QWidget()
        layout = QVBoxLayout()
        btn = QPushButton("📂 Load RGB Image")
        btn.clicked.connect(self.load_image)
        self.load_label = QLabel("No image loaded yet\nClick the button above")
        self.load_label.setAlignment(Qt.AlignCenter)
        self.load_label.setStyleSheet("font-size: 16px; color: #666;")
        layout.addStretch()
        layout.addWidget(btn, alignment=Qt.AlignCenter)
        layout.addWidget(self.load_label)
        layout.addStretch()
        widget.setLayout(layout)
        return widget

    def load_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Images (*.jpg *.png *.bmp *.jpeg)")
        if path:
            bgr = cv2.imread(path)
            self.current_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            self.show_image(self.load_label, self.current_img)
            self.statusBar().showMessage(f"Loaded: {path.split('/')[-1]}")

    # ====================== TAB 2: NOISE (unchanged but prettier) ======================
    def create_noise_tab(self):
        # (Same as before - I kept it clean)
        widget = QWidget()
        layout = QHBoxLayout()
        ctrl = QGroupBox("Noise Parameters")
        form = QGridLayout()

        self.noise_type = QComboBox()
        self.noise_type.addItems(["Gaussian", "Uniform", "Salt & Pepper"])
        self.noise_param = QSpinBox(); self.noise_param.setRange(1, 100); self.noise_param.setValue(25)

        apply_btn = QPushButton("Apply Noise & Save")
        apply_btn.clicked.connect(self.apply_noise)

        form.addWidget(QLabel("Type:"), 0, 0)
        form.addWidget(self.noise_type, 0, 1)
        form.addWidget(QLabel("Strength:"), 1, 0)
        form.addWidget(self.noise_param, 1, 1)
        form.addWidget(apply_btn, 2, 0, 1, 2)
        ctrl.setLayout(form)

        self.noise_orig = QLabel()
        self.noise_result = QLabel()
        layout.addWidget(ctrl)
        layout.addWidget(self.noise_orig)
        layout.addWidget(self.noise_result)
        widget.setLayout(layout)
        return widget

    def apply_noise(self):
        if self.current_img is None: 
            QMessageBox.warning(self, "Warning", "Please load an image first!")
            return
        t = self.noise_type.currentText()
        p = self.noise_param.value()
        if t == "Gaussian": result = add_gaussian_noise(self.current_img, p)
        elif t == "Uniform": result = add_uniform_noise(self.current_img, p)
        else: result = add_salt_pepper_noise(self.current_img, p/1000.0)

        self.show_image(self.noise_orig, rgb_to_gray(self.current_img))
        self.show_image(self.noise_result, result)
        cv2.imwrite(f"results/noisy_{t.lower().replace(' ','')}.jpg", cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
        self.statusBar().showMessage(f"{t} noise applied")

    # ====================== TAB 3: SPATIAL LOW-PASS (with sigma) ======================
    def create_spatial_filter_tab(self):
        widget = QWidget()
        layout = QHBoxLayout()
        ctrl = QGroupBox("Spatial Low-Pass Filters")
        form = QGridLayout()

        self.filter_type = QComboBox()
        self.filter_type.addItems(["Average", "Gaussian", "Median"])
        self.ksize = QSpinBox(); self.ksize.setRange(3, 31); self.ksize.setSingleStep(2); self.ksize.setValue(5)
        self.sigma_label = QLabel("Sigma:")
        self.sigma = QDoubleSpinBox(); self.sigma.setRange(0.1, 10.0); self.sigma.setValue(2.5); self.sigma.setDecimals(1)

        apply_btn = QPushButton("Apply Filter & Save")
        apply_btn.clicked.connect(self.apply_spatial_filter)

        form.addWidget(QLabel("Filter:"), 0, 0); form.addWidget(self.filter_type, 0, 1)
        form.addWidget(QLabel("Kernel size:"), 1, 0); form.addWidget(self.ksize, 1, 1)
        form.addWidget(self.sigma_label, 2, 0); form.addWidget(self.sigma, 2, 1)
        form.addWidget(apply_btn, 3, 0, 1, 2)
        ctrl.setLayout(form)

        self.filter_orig = QLabel()
        self.filter_result = QLabel()
        layout.addWidget(ctrl)
        layout.addWidget(self.filter_orig)
        layout.addWidget(self.filter_result)
        widget.setLayout(layout)
        return widget

    def apply_spatial_filter(self):
        if self.current_img is None: return
        k = self.ksize.value()
        if k % 2 == 0: k += 1
        t = self.filter_type.currentText()
        if t == "Average": result = average_filter(self.current_img, k)
        elif t == "Gaussian": result = gaussian_filter(self.current_img, k, self.sigma.value())
        else: result = median_filter(self.current_img, k)

        self.show_image(self.filter_orig, rgb_to_gray(self.current_img))
        self.show_image(self.filter_result, result)
        cv2.imwrite(f"results/spatial_{t.lower()}_k{k}.jpg", result)
        self.statusBar().showMessage(f"{t} filter applied (k={k})")

    # ====================== TAB 4: FREQUENCY DOMAIN (NEW - High & Low Pass) ======================
    def create_frequency_tab(self):
        widget = QWidget()
        layout = QHBoxLayout()
        ctrl = QGroupBox("Frequency Domain Filters")
        form = QGridLayout()

        self.freq_type = QComboBox()
        self.freq_type.addItems(["Low-pass (Blur)", "High-pass (Edges)"])
        self.cutoff = QSpinBox(); self.cutoff.setRange(5, 150); self.cutoff.setValue(40)

        apply_btn = QPushButton("Apply Frequency Filter & Save")
        apply_btn.clicked.connect(self.apply_frequency_filter)

        form.addWidget(QLabel("Filter Type:"), 0, 0); form.addWidget(self.freq_type, 0, 1)
        form.addWidget(QLabel("Cutoff Radius:"), 1, 0); form.addWidget(self.cutoff, 1, 1)
        form.addWidget(apply_btn, 2, 0, 1, 2)
        ctrl.setLayout(form)

        self.freq_orig = QLabel()
        self.freq_result = QLabel()
        layout.addWidget(ctrl)
        layout.addWidget(self.freq_orig)
        layout.addWidget(self.freq_result)
        widget.setLayout(layout)
        return widget

    def apply_frequency_filter(self):
        if self.current_img is None:
            QMessageBox.warning(self, "Warning", "Load an image first!")
            return
        cutoff = self.cutoff.value()
        t = self.freq_type.currentText()
        if "Low" in t:
            result = low_pass_freq(self.current_img, cutoff)
        else:
            result = high_pass_freq(self.current_img, cutoff)

        self.show_image(self.freq_orig, rgb_to_gray(self.current_img))
        self.show_image(self.freq_result, result)
        cv2.imwrite(f"results/freq_{t.split()[0].lower()}_cutoff{cutoff}.jpg", result)
        self.statusBar().showMessage(f"{t} applied (cutoff = {cutoff})")

    # ====================== TAB 5: HISTOGRAM ======================
    def create_hist_tab(self):
        widget = QWidget()
        layout = QVBoxLayout()
        btn = QPushButton("📊 Show Histogram of Current Image")
        btn.clicked.connect(self.show_histogram)
        self.hist_canvas = FigureCanvas(plt.figure(figsize=(10, 5)))
        layout.addWidget(btn)
        layout.addWidget(self.hist_canvas)
        widget.setLayout(layout)
        return widget

        # ====================== TAB 5: EDGE DETECTION ======================
    def create_edge_tab(self):
        widget = QWidget()
        layout = QVBoxLayout()

        ctrl = QGroupBox("Edge Detection (from scratch except Canny)")
        form = QGridLayout()

        self.edge_type = QComboBox()
        self.edge_type.addItems(["Sobel", "Roberts", "Prewitt", "Canny"])
        self.edge_type.currentTextChanged.connect(self.update_edge_ui)

        self.low_thresh = QSpinBox()
        self.low_thresh.setRange(0, 255)
        self.low_thresh.setValue(50)
        self.high_thresh = QSpinBox()
        self.high_thresh.setRange(0, 255)
        self.high_thresh.setValue(150)

        self.low_label = QLabel("Canny Low Threshold:")
        self.high_label = QLabel("Canny High Threshold:")

        apply_btn = QPushButton("Detect Edges & Save")
        apply_btn.clicked.connect(self.apply_edge_detection)

        form.addWidget(QLabel("Detector:"), 0, 0)
        form.addWidget(self.edge_type, 0, 1)
        form.addWidget(self.low_label, 1, 0)
        form.addWidget(self.low_thresh, 1, 1)
        form.addWidget(self.high_label, 2, 0)
        form.addWidget(self.high_thresh, 2, 1)
        form.addWidget(apply_btn, 3, 0, 1, 2)
        ctrl.setLayout(form)

        layout.addWidget(ctrl)

        # 2x2 Image Grid
        grid = QGridLayout()
        self.edge_orig = QLabel("Original (Gray)")
        self.edge_x = QLabel("X Direction")
        self.edge_y = QLabel("Y Direction")
        self.edge_combined = QLabel("Combined / Canny")

        for lbl in [self.edge_orig, self.edge_x, self.edge_y, self.edge_combined]:
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setMinimumSize(400, 300)
            lbl.setStyleSheet("border: 2px solid #4CAF50; border-radius: 8px;")

        grid.addWidget(self.edge_orig, 0, 0)
        grid.addWidget(self.edge_x, 0, 1)
        grid.addWidget(self.edge_y, 1, 0)
        grid.addWidget(self.edge_combined, 1, 1)

        layout.addLayout(grid)
        widget.setLayout(layout)

        self.update_edge_ui()   # initial state
        return widget

    def update_edge_ui(self):
        is_canny = self.edge_type.currentText() == "Canny"
        self.low_label.setVisible(is_canny)
        self.low_thresh.setVisible(is_canny)
        self.high_label.setVisible(is_canny)
        self.high_thresh.setVisible(is_canny)

    def apply_edge_detection(self):
        if self.current_img is None:
            QMessageBox.warning(self, "Warning", "Load an image first!")
            return

        method = self.edge_type.currentText()
        gray_orig = rgb_to_gray(self.current_img)
        self.show_image(self.edge_orig, gray_orig)

        if method == "Canny":
            low = self.low_thresh.value()
            high = self.high_thresh.value()
            result = canny_edge(self.current_img, low, high)

            self.edge_x.clear()
            self.edge_y.clear()
            self.show_image(self.edge_x, np.zeros((100,100), np.uint8))  # dummy to clear
            self.show_image(self.edge_y, np.zeros((100,100), np.uint8))
            self.edge_x.setText("N/A for Canny")
            self.edge_y.setText("N/A for Canny")
            self.show_image(self.edge_combined, result)

            cv2.imwrite(f"results/edge_canny_l{low}_h{high}.jpg", result)

        else:
            # === Compute edges (from scratch) ===
            if method == "Sobel":
                x_img = sobel_x(self.current_img)
                y_img = sobel_y(self.current_img)
                combined = sobel_combined(self.current_img)
            elif method == "Roberts":
                x_img = roberts_x(self.current_img)
                y_img = roberts_y(self.current_img)
                combined = roberts_combined(self.current_img)
            else:  # Prewitt
                x_img = prewitt_x(self.current_img)
                y_img = prewitt_y(self.current_img)
                combined = prewitt_combined(self.current_img)

            # === Show images (NO setText after this!) ===
            self.show_image(self.edge_x, x_img)
            self.show_image(self.edge_y, y_img)
            self.show_image(self.edge_combined, combined)

            cv2.imwrite(f"results/edge_{method.lower()}.jpg", combined)

        self.statusBar().showMessage(f"{method} edges detected successfully")
        self.edge_orig.repaint()
        self.edge_x.repaint()
        self.edge_y.repaint()
        self.edge_combined.repaint()

        # ====================== TAB 6: HISTOGRAM EQUALIZATION ======================
    def create_equalization_tab(self):
        widget = QWidget()
        layout = QHBoxLayout()
        ctrl = QGroupBox("Histogram Equalization")
        form = QGridLayout()
        self.eq_type = QComboBox()
        self.eq_type.addItems(["Global", "CLAHE-like (Local)"])
        apply_btn = QPushButton("Equalize & Save")
        apply_btn.clicked.connect(self.apply_equalization)
        form.addWidget(QLabel("Method:"), 0, 0)
        form.addWidget(self.eq_type, 0, 1)
        form.addWidget(apply_btn, 1, 0, 1, 2)
        ctrl.setLayout(form)

        self.eq_orig = QLabel()
        self.eq_result = QLabel()
        layout.addWidget(ctrl)
        layout.addWidget(self.eq_orig)
        layout.addWidget(self.eq_result)
        widget.setLayout(layout)
        return widget

    def apply_equalization(self):
        if self.current_img is None: return
        if self.eq_type.currentText() == "Global":
            result = histogram_equalization(self.current_img)
        else:
            # Simple CLAHE-like (you can improve later)
            result = histogram_equalization(self.current_img)  # for now same, but you can note in report
        self.show_image(self.eq_orig, rgb_to_gray(self.current_img))
        self.show_image(self.eq_result, result)
        cv2.imwrite("results/equalized.jpg", result)
        self.statusBar().showMessage("Histogram Equalization applied")

    # ====================== TAB 7: NORMALIZATION & THRESHOLDING ======================
    def create_threshold_tab(self):
        widget = QWidget()
        layout = QHBoxLayout()
        ctrl = QGroupBox("Normalization & Thresholding")
        form = QGridLayout()

        self.th_method = QComboBox()
        self.th_method.addItems(["Normalize", "Global Threshold", "Adaptive Threshold"])
        self.th_param = QSpinBox()
        self.th_param.setRange(0, 255)
        self.th_param.setValue(127)

        apply_btn = QPushButton("Apply & Save")
        apply_btn.clicked.connect(self.apply_threshold)

        form.addWidget(QLabel("Operation:"), 0, 0)
        form.addWidget(self.th_method, 0, 1)
        form.addWidget(QLabel("Threshold/Level:"), 1, 0)
        form.addWidget(self.th_param, 1, 1)
        form.addWidget(apply_btn, 2, 0, 1, 2)
        ctrl.setLayout(form)

        self.th_orig = QLabel()
        self.th_result = QLabel()
        layout.addWidget(ctrl)
        layout.addWidget(self.th_orig)
        layout.addWidget(self.th_result)
        widget.setLayout(layout)
        return widget

    def apply_threshold(self):
        if self.current_img is None: return
        op = self.th_method.currentText()
        p = self.th_param.value()
        if op == "Normalize":
            result = normalize_image(self.current_img)
        elif op == "Global Threshold":
            result = global_threshold(self.current_img, p)
        else:
            result = adaptive_threshold(self.current_img, block_size=11, C=p)
        self.show_image(self.th_orig, rgb_to_gray(self.current_img))
        self.show_image(self.th_result, result)
        cv2.imwrite(f"results/{op.lower().replace(' ','_')}.jpg", result)
        self.statusBar().showMessage(f"{op} applied")

    # ====================== TAB 8: COLOR RGB ANALYSIS ======================
    def create_color_tab(self):
        widget = QWidget()
        layout = QVBoxLayout()
        btn = QPushButton("📊 Analyze RGB Channels + CDF")
        btn.clicked.connect(self.show_rgb_analysis)
        self.color_canvas = FigureCanvas(plt.figure(figsize=(12, 8)))
        layout.addWidget(btn)
        layout.addWidget(self.color_canvas)
        widget.setLayout(layout)
        return widget

    def show_rgb_analysis(self):
        if self.current_img is None or len(self.current_img.shape) != 3: return
        r, g, b = split_rgb(self.current_img)
        hist_r = compute_histogram(r)
        hist_g = compute_histogram(g)
        hist_b = compute_histogram(b)
        cdf_r = compute_cdf(hist_r)
        cdf_g = compute_cdf(hist_g)
        cdf_b = compute_cdf(hist_b)

        fig = self.color_canvas.figure
        fig.clear()
        ax = fig.subplots(2, 3)
        ax[0,0].plot(hist_r, 'r'); ax[0,0].set_title("Red Histogram")
        ax[0,1].plot(hist_g, 'g'); ax[0,1].set_title("Green Histogram")
        ax[0,2].plot(hist_b, 'b'); ax[0,2].set_title("Blue Histogram")
        ax[1,0].plot(cdf_r, 'r'); ax[1,0].set_title("Red CDF")
        ax[1,1].plot(cdf_g, 'g'); ax[1,1].set_title("Green CDF")
        ax[1,2].plot(cdf_b, 'b'); ax[1,2].set_title("Blue CDF")
        fig.suptitle("RGB Histograms & Cumulative Distribution Functions (for Equalization)")
        self.color_canvas.draw()

    # ====================== TAB 9: HYBRID IMAGES ======================
    def create_hybrid_tab(self):
        widget = QWidget()
        layout = QVBoxLayout()
        ctrl = QGroupBox("Hybrid Images (Low freq A + High freq B)")
        form = QGridLayout()

        self.btn_load_a = QPushButton("Load Image A (Low Freq)")
        self.btn_load_b = QPushButton("Load Image B (High Freq)")
        self.hybrid_cutoff = QSpinBox(); self.hybrid_cutoff.setRange(5, 100); self.hybrid_cutoff.setValue(30)
        apply_btn = QPushButton("Create Hybrid & Save")
        apply_btn.clicked.connect(self.apply_hybrid)

        form.addWidget(self.btn_load_a, 0, 0)
        form.addWidget(self.btn_load_b, 0, 1)
        form.addWidget(QLabel("Cutoff Radius:"), 1, 0)
        form.addWidget(self.hybrid_cutoff, 1, 1)
        form.addWidget(apply_btn, 2, 0, 1, 2)
        ctrl.setLayout(form)

        self.hybrid_a = QLabel("Image A")
        self.hybrid_b = QLabel("Image B")
        self.hybrid_result = QLabel("Hybrid Result")
        hlayout = QHBoxLayout()
        hlayout.addWidget(self.hybrid_a)
        hlayout.addWidget(self.hybrid_b)
        hlayout.addWidget(self.hybrid_result)
        layout.addWidget(ctrl)
        layout.addLayout(hlayout)
        widget.setLayout(layout)

        self.img_a = None
        self.img_b = None
        self.btn_load_a.clicked.connect(self.load_hybrid_a)
        self.btn_load_b.clicked.connect(self.load_hybrid_b)
        return widget

    def load_hybrid_a(self):
        path, _ = QFileDialog.getOpenFileName(self, "Image A")
        if path:
            self.img_a = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            self.show_image(self.hybrid_a, self.img_a)

    def load_hybrid_b(self):
        path, _ = QFileDialog.getOpenFileName(self, "Image B")
        if path:
            self.img_b = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            self.show_image(self.hybrid_b, self.img_b)

    def apply_hybrid(self):
        if self.img_a is None or self.img_b is None:
            QMessageBox.warning(self, "Warning", "Load both images!")
            return
        cutoff = self.hybrid_cutoff.value()
        result = hybrid_image(self.img_a, self.img_b, cutoff)
        self.show_image(self.hybrid_result, result)
        cv2.imwrite(f"results/hybrid_cutoff{cutoff}.jpg", result)
        self.statusBar().showMessage("Hybrid image created!")

    def show_histogram(self):
        if self.current_img is None: return
        hist = compute_histogram(self.current_img)
        fig = self.hist_canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        ax.plot(hist, color='#4CAF50', linewidth=2)
        ax.set_title("Histogram & Distribution", fontsize=14)
        ax.set_xlabel("Pixel Intensity (0-255)")
        ax.set_ylabel("Frequency")
        ax.grid(True, alpha=0.3)
        self.hist_canvas.draw()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ImageApp()
    window.show()
    sys.exit(app.exec_())