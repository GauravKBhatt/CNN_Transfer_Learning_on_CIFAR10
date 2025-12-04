# app.py - Binary Image Labeling Desktop App
# Run: python app.py

import sys
import os
from pathlib import Path
import pandas as pd
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                               QHBoxLayout, QLabel, QPushButton, QFileDialog, 
                               QMessageBox, QDialog, QComboBox, QSpinBox, QDialogButtonBox,
                               QFormLayout)
from PySide6.QtGui import QPixmap, QKeyEvent
from PySide6.QtCore import Qt
from sklearn.model_selection import train_test_split
from torchvision import datasets
from PIL import Image
import random

class LoadFolderDialog(QDialog):
    """Dialog for loading folder with options"""
    def __init__(self, total_images, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Load Images")
        self.setModal(True)
        self.total_images = total_images
        
        layout = QVBoxLayout(self)
        
        # Info
        info = QLabel(f"Found {total_images} images in the folder.")
        layout.addWidget(info)
        
        # Form layout for options
        form_layout = QFormLayout()
        
        # Number of images to load
        self.count_spin = QSpinBox()
        self.count_spin.setMinimum(1)
        self.count_spin.setMaximum(total_images)
        self.count_spin.setValue(min(200, total_images))
        form_layout.addRow("Number of images to load:", self.count_spin)
        
        # Shuffle option
        self.shuffle_combo = QComboBox()
        self.shuffle_combo.addItems(["Yes (Random)", "No (Alphabetical)"])
        self.shuffle_combo.setCurrentIndex(0)
        form_layout.addRow("Shuffle images:", self.shuffle_combo)
        
        layout.addLayout(form_layout)
        
        # Note
        note = QLabel("Note: Shuffling helps avoid bias when labeling.")
        note.setStyleSheet("color: #666; font-size: 11px; font-style: italic;")
        layout.addWidget(note)
        
        # Buttons
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
    
    def get_options(self):
        """Returns (count, shuffle)"""
        return (
            self.count_spin.value(),
            self.shuffle_combo.currentIndex() == 0  # True if "Yes (Random)"
        )


class CIFAR10Dialog(QDialog):
    """Dialog for selecting CIFAR-10 classes to export"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Load CIFAR-10 Subset")
        self.setModal(True)
        
        layout = QVBoxLayout(self)
        
        # Instructions
        info = QLabel(
            "Select 2 classes from CIFAR-10 to create a binary classification dataset.\n"
            "200 images will be exported (100 per class)."
        )
        info.setWordWrap(True)
        layout.addWidget(info)
        
        # Class names
        self.class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                           'dog', 'frog', 'horse', 'ship', 'truck']
        
        # Class A selection
        class_a_layout = QHBoxLayout()
        class_a_layout.addWidget(QLabel("Class A (label 0):"))
        self.class_a_combo = QComboBox()
        self.class_a_combo.addItems(self.class_names)
        self.class_a_combo.setCurrentIndex(3)  # cat
        class_a_layout.addWidget(self.class_a_combo)
        layout.addLayout(class_a_layout)
        
        # Class B selection
        class_b_layout = QHBoxLayout()
        class_b_layout.addWidget(QLabel("Class B (label 1):"))
        self.class_b_combo = QComboBox()
        self.class_b_combo.addItems(self.class_names)
        self.class_b_combo.setCurrentIndex(5)  # dog
        class_b_layout.addWidget(self.class_b_combo)
        layout.addLayout(class_b_layout)
        
        # Images per class
        count_layout = QHBoxLayout()
        count_layout.addWidget(QLabel("Images per class:"))
        self.count_spin = QSpinBox()
        self.count_spin.setMinimum(10)
        self.count_spin.setMaximum(500)
        self.count_spin.setValue(100)
        count_layout.addWidget(self.count_spin)
        layout.addLayout(count_layout)
        
        # Buttons
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
    
    def get_selection(self):
        """Returns (class_a_idx, class_b_idx, count_per_class)"""
        return (
            self.class_a_combo.currentIndex(),
            self.class_b_combo.currentIndex(),
            self.count_spin.value()
        )


class ImageLabeler(QMainWindow):
    def __init__(self):
        super().__init__()
        self.image_files = []
        self.current_index = 0
        self.labels = {}
        self.output_dir = Path("output")
        self.output_dir.mkdir(exist_ok=True)
        
        # Load existing labels if available
        self.load_existing_labels()
        
        self.setup_ui()
        self.setWindowTitle("Image Labeler - Binary Classification")
        self.resize(800, 600)
    
    def setup_ui(self):
        # Main widget
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)
        
        # Image display
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(600, 400)
        self.image_label.setStyleSheet("border: 2px solid #ccc; background: #f0f0f0;")
        layout.addWidget(self.image_label)
        
        # Status info
        self.status_label = QLabel("No images loaded. Click 'Open Folder' to start.")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("font-size: 14px; padding: 10px;")
        layout.addWidget(self.status_label)
        
        # Last label info
        self.last_label = QLabel("Last Label: None")
        self.last_label.setAlignment(Qt.AlignCenter)
        self.last_label.setStyleSheet("font-size: 12px; color: #666;")
        layout.addWidget(self.last_label)
        
        # Buttons
        button_layout = QHBoxLayout()
        
        self.open_btn = QPushButton("Open Folder")
        self.open_btn.clicked.connect(self.open_folder)
        button_layout.addWidget(self.open_btn)
        
        self.cifar_btn = QPushButton("Load CIFAR-10 Subset")
        self.cifar_btn.clicked.connect(self.load_cifar10)
        button_layout.addWidget(self.cifar_btn)
        
        self.split_btn = QPushButton("Generate Splits (70/15/15)")
        self.split_btn.clicked.connect(self.generate_splits)
        self.split_btn.setEnabled(False)
        button_layout.addWidget(self.split_btn)
        
        layout.addLayout(button_layout)
        
        # Instructions
        instructions = QLabel(
            "Controls:\n"
            "A = Class 0  |  B = Class 1  |  ← → = Navigate  |  Esc = Quit"
        )
        instructions.setAlignment(Qt.AlignCenter)
        instructions.setStyleSheet("font-size: 11px; color: #888; padding: 10px;")
        layout.addWidget(instructions)
    
    def load_existing_labels(self):
        """Load labels from existing CSV if available"""
        labels_path = self.output_dir / "labels.csv"
        if labels_path.exists():
            df = pd.read_csv(labels_path)
            self.labels = dict(zip(df['filename'], df['label']))
    
    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Image Folder")
        if folder:
            # First, count images
            valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
            all_images = [
                str(file) for file in Path(folder).iterdir()
                if file.suffix.lower() in valid_extensions
            ]
            
            if not all_images:
                QMessageBox.warning(self, "No Images", "No valid images found in folder!")
                return
            
            # Show dialog to ask how many images and shuffle option
            dialog = LoadFolderDialog(len(all_images), self)
            if dialog.exec() == QDialog.Accepted:
                count, shuffle = dialog.get_options()
                self.load_images(folder, count, shuffle)
    
    
    def load_cifar10(self):
        """Load a binary subset from CIFAR-10"""
        dialog = CIFAR10Dialog(self)
        if dialog.exec() == QDialog.Accepted:
            class_a, class_b, count = dialog.get_selection()
            
            if class_a == class_b:
                QMessageBox.warning(self, "Same Class", 
                                  "Please select two different classes!")
                return
            
            # Show progress
            QMessageBox.information(self, "Loading", 
                                  "Downloading and extracting CIFAR-10...\n"
                                  "This may take a minute on first run.")
            
            try:
                # Create images directory
                images_dir = Path("cifar10_binary")
                images_dir.mkdir(exist_ok=True)
                
                # Clear existing images
                for file in images_dir.glob("*.png"):
                    file.unlink()
                
                # Load CIFAR-10
                dataset = datasets.CIFAR10(root='./data', train=True, download=True)
                
                class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                             'dog', 'frog', 'horse', 'ship', 'truck']
                
                # Extract images
                count_a = 0
                count_b = 0
                
                for i, (img, label) in enumerate(dataset):
                    if label == class_a and count_a < count:
                        # Save as PNG
                        img.save(images_dir / f"{class_names[class_a]}_{count_a:04d}.png")
                        count_a += 1
                    elif label == class_b and count_b < count:
                        img.save(images_dir / f"{class_names[class_b]}_{count_b:04d}.png")
                        count_b += 1
                    
                    if count_a >= count and count_b >= count:
                        break
                
                # Load the images
                self.load_images(str(images_dir))
                
                QMessageBox.information(self, "Success", 
                                      f"Loaded {count_a + count_b} images:\n"
                                      f"Class A ({class_names[class_a]}): {count_a}\n"
                                      f"Class B ({class_names[class_b]}): {count_b}\n\n"
                                      f"Label them as:\n"
                                      f"A = {class_names[class_a]} (Class 0)\n"
                                      f"B = {class_names[class_b]} (Class 1)")
                
            except Exception as e:
                QMessageBox.critical(self, "Error", 
                                   f"Failed to load CIFAR-10:\n{str(e)}")
    
    
    def load_images(self, folder_path, count=None, shuffle=True):
        # Valid image extensions
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
        
        # Get all image files
        all_images = []
        for file in Path(folder_path).iterdir():
            if file.suffix.lower() in valid_extensions:
                all_images.append(str(file))
        
        if not all_images:
            QMessageBox.warning(self, "No Images", "No valid images found in folder!")
            return
        
        # Shuffle if requested
        if shuffle:
            random.shuffle(all_images)
        else:
            all_images.sort()
        
        # Limit to requested count
        if count is not None:
            self.image_files = all_images[:count]
        else:
            self.image_files = all_images
        
        self.current_index = 0
        self.show_current_image()
        self.split_btn.setEnabled(True)
        
        # Update window title with folder info
        folder_name = Path(folder_path).name
        shuffle_text = "shuffled" if shuffle else "ordered"
        self.setWindowTitle(
            f"Image Labeler - {folder_name} ({len(self.image_files)} images, {shuffle_text})"
        )
    
    
    def show_current_image(self):
        if not self.image_files:
            return
        
        # Load and display image
        image_path = self.image_files[self.current_index]
        pixmap = QPixmap(image_path)
        
        # Scale to fit label
        scaled_pixmap = pixmap.scaled(
            self.image_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.image_label.setPixmap(scaled_pixmap)
        
        # Update status
        filename = Path(image_path).name
        total = len(self.image_files)
        labeled_count = len(self.labels)
        current_label = self.labels.get(filename, "Unlabeled")
        
        self.status_label.setText(
            f"Image {self.current_index + 1}/{total} - "
            f"Labeled: {labeled_count}/{total} - "
            f"Current: {current_label}"
        )
    
    def save_label(self, label):
        filename = Path(self.image_files[self.current_index]).name
        self.labels[filename] = label
        
        # Save to CSV
        df = pd.DataFrame(list(self.labels.items()), columns=['filename', 'label'])
        df = df.sort_values('filename')
        df.to_csv(self.output_dir / "labels.csv", index=False)
        
        # Update UI
        label_name = "Class 0" if label == 0 else "Class 1"
        self.last_label.setText(f"Last Label: {label_name}")
        self.last_label.setStyleSheet(
            f"font-size: 12px; color: {'#2ecc71' if label == 0 else '#3498db'}; font-weight: bold;"
        )
        
        # Auto-advance
        self.next_image()
    
    def next_image(self):
        if self.current_index < len(self.image_files) - 1:
            self.current_index += 1
            self.show_current_image()
    
    def prev_image(self):
        if self.current_index > 0:
            self.current_index -= 1
            self.show_current_image()
    
    def generate_splits(self):
        if not self.labels:
            QMessageBox.warning(self, "No Labels", "Please label some images first!")
            return
        
        # Load labels
        df = pd.read_csv(self.output_dir / "labels.csv")
        
        if len(df) < 10:
            QMessageBox.warning(self, "Too Few Labels", 
                              "Need at least 10 labeled images for splits!")
            return
        
        try:
            # Check if we have both classes
            if len(df['label'].unique()) < 2:
                QMessageBox.warning(self, "Single Class", 
                                  "Need both classes (0 and 1) for balanced splits!")
                return
            
            # Train/val/test split with stratification
            train_ratio = 0.7
            val_ratio = 0.15
            test_ratio = 0.15
            
            # First split: train vs (val+test)
            train_df, temp_df = train_test_split(
                df, test_size=(1 - train_ratio),
                stratify=df['label'], random_state=42
            )
            
            # Second split: val vs test
            val_size = val_ratio / (val_ratio + test_ratio)
            val_df, test_df = train_test_split(
                temp_df, test_size=(1 - val_size),
                stratify=temp_df['label'], random_state=42
            )
            
            # Add split column
            train_df['split'] = 'train'
            val_df['split'] = 'val'
            test_df['split'] = 'test'
            
            # Combine
            splits_df = pd.concat([train_df, val_df, test_df])
            splits_df = splits_df.sort_values('filename')
            splits_df.to_csv(self.output_dir / "splits.csv", index=False)
            
            # Show summary
            summary = f"Splits Generated Successfully!\n\n"
            summary += f"Train: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)\n"
            summary += f"  Class 0: {(train_df['label']==0).sum()}\n"
            summary += f"  Class 1: {(train_df['label']==1).sum()}\n\n"
            summary += f"Val: {len(val_df)} ({len(val_df)/len(df)*100:.1f}%)\n"
            summary += f"  Class 0: {(val_df['label']==0).sum()}\n"
            summary += f"  Class 1: {(val_df['label']==1).sum()}\n\n"
            summary += f"Test: {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)\n"
            summary += f"  Class 0: {(test_df['label']==0).sum()}\n"
            summary += f"  Class 1: {(test_df['label']==1).sum()}\n\n"
            summary += f"Saved to: {self.output_dir / 'splits.csv'}"
            
            QMessageBox.information(self, "Success", summary)
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to generate splits:\n{str(e)}")
    
    def keyPressEvent(self, event: QKeyEvent):
        if not self.image_files:
            return
        
        key = event.key()
        
        # A = Class 0
        if key == Qt.Key_A:
            self.save_label(0)
        
        # B = Class 1
        elif key == Qt.Key_B:
            self.save_label(1)
        
        # Arrow keys for navigation
        elif key == Qt.Key_Right:
            self.next_image()
        elif key == Qt.Key_Left:
            self.prev_image()
        
        # Esc to quit
        elif key == Qt.Key_Escape:
            self.close()

def main():
    app = QApplication(sys.argv)
    window = ImageLabeler()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()