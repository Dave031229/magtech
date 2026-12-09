import sys, os, json, uuid, shutil, cv2, numpy as np
from datetime import datetime
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QPushButton, QComboBox, QLabel, QMessageBox, QInputDialog,
                             QDialog, QDoubleSpinBox, QFormLayout, QGroupBox, QListWidget,
                             QSplitter, QTabWidget, QTableWidget, QTableWidgetItem,
                             QHeaderView, QTextEdit, QRadioButton, QButtonGroup, QCheckBox)
from PyQt5.QtCore import Qt, QTimer, QRect, QPoint, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QFont

os.environ["OPENCV_LOG_LEVEL"] = "FATAL"

# ============================================================
# CONFIG — company logo
# ============================================================
LOGO_PATH = "mcIco.png"          # place this file next to the script
LOGO_MAX_W = 140                         # px
LOGO_MAX_H = 60                          # px
LOGO_OPACITY = 0.85
LOGO_MARGIN = 12                         # px from edges


# ============================================================
# MODELS
# ============================================================
class NgRegion:
    def __init__(self, ng_type="Defect", rel_x=0.0, rel_y=0.0, rel_w=0.0, rel_h=0.0):
        self.id = uuid.uuid4().hex[:8]
        self.ng_type = ng_type
        self.rel_x, self.rel_y = rel_x, rel_y
        self.rel_width, self.rel_height = rel_w, rel_h
        self.match_percent = 60.0
        self.samples = []
        self.enabled = True

    def to_dict(self): return self.__dict__

    @classmethod
    def from_dict(cls, d):
        o = cls()
        for k, v in d.items(): setattr(o, k, v)
        return o


class Recipe:
    def __init__(self, name="Product"):
        self.id = uuid.uuid4().hex[:10]
        self.name = name
        self.created = datetime.now().isoformat()
        self.object_samples = []
        self.object_width = 0
        self.object_height = 0
        self.object_match_percent = 55.0
        self.ng_match_percent = 60.0
        self.ng_regions = []

    def to_dict(self):
        d = self.__dict__.copy()
        d["ng_regions"] = [ng.to_dict() for ng in self.ng_regions]
        return d

    @classmethod
    def from_dict(cls, d):
        r = cls(d.get("name", "Product"))
        for k, v in d.items():
            if k == "ng_regions":
                r.ng_regions = [NgRegion.from_dict(x) for x in v]
            else:
                setattr(r, k, v)
        return r


class RecipeStore:
    def __init__(self, root):
        self.root = os.path.join(root, "Dataset", "Database")
        os.makedirs(self.root, exist_ok=True)
        self.index = os.path.join(self.root, "recipes.json")
        self.recipes = []
        self.load()

    def _dir(self, rid):
        p = os.path.join(self.root, rid)
        os.makedirs(p, exist_ok=True)
        return p

    def load(self):
        self.recipes.clear()
        if not os.path.exists(self.index): return
        with open(self.index) as f:
            idx = json.load(f)
        for row in idx:
            rp = os.path.join(self.root, row["id"], "recipe.json")
            if not os.path.exists(rp): continue
            with open(rp) as f:
                self.recipes.append(Recipe.from_dict(json.load(f)))

    def _save_index(self):
        with open(self.index, "w") as f:
            json.dump([{"id": r.id, "name": r.name, "created": r.created} for r in self.recipes],
                      f, indent=2)

    def save(self, recipe):
        d = self._dir(recipe.id)
        with open(os.path.join(d, "recipe.json"), "w") as f:
            json.dump(recipe.to_dict(), f, indent=2)
        if recipe not in self.recipes:
            self.recipes.append(recipe)
        self._save_index()

    def delete(self, recipe):
        shutil.rmtree(os.path.join(self.root, recipe.id), ignore_errors=True)
        if recipe in self.recipes: self.recipes.remove(recipe)
        self._save_index()


# ============================================================
# TEACH FORM
# ============================================================
class TeachForm(QDialog):
    saved = pyqtSignal(object)

    def __init__(self, frame, store, existing=None):
        super().__init__()
        self.setWindowTitle("Teach — Register Product & Defects")
        self.setModal(True)
        self.setFixedSize(1320, 830)

        self.frame = frame.copy()
        self.store = store
        self.recipe = existing if existing else Recipe()
        self.is_edit = existing is not None

        self.step = 1
        self.judgment = None
        self.is_drag = False
        self.drag_start = QPoint()
        self.drag_rect = QRect()
        self.obj_rect = QRect()
        self.pending_ng_crops = []

        if self.is_edit and self.recipe.object_samples:
            self.auto_find_object()

        self.build_ui()
        self.update_canvas()
        self.sync_step_ui()
        self.refresh_ng_table()

        if self.is_edit:
            if self.recipe.ng_regions:
                self.judgment = "NG"
                self.radio_ng.setChecked(True)
            else:
                self.judgment = "GOOD"
                self.radio_good.setChecked(True)

    def auto_find_object(self):
        img_dir = self.store._dir(self.recipe.id)
        prod_tpl = DetectionEngine.average_gray_from_samples(img_dir, self.recipe.object_samples)
        if prod_tpl is None: return

        gray = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)
        if gray.shape[0] < prod_tpl.shape[0] or gray.shape[1] < prod_tpl.shape[1]: return

        res = cv2.matchTemplate(gray, prod_tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)

        if max_val >= 0.40:
            x, y = max_loc
            h, w = prod_tpl.shape
            self.obj_rect = QRect(x, y, w, h)
            return

        orb_pct, orb_rect = DetectionEngine.orb_match(gray, prod_tpl)
        if orb_pct >= 40.0 and orb_rect:
            x, y, w, h = orb_rect
            self.obj_rect = QRect(x, y, w, h)

    def build_ui(self):
        root = QVBoxLayout(self)

        head = QHBoxLayout()
        head.addWidget(QLabel("<h2>Teach Form</h2>"))
        head.addWidget(QLabel("Product Name:"))
        self.lbl_name = QLabel(self.recipe.name)
        self.lbl_name.setStyleSheet("font-weight:bold;color:#2980b9;font-size:14px;")
        btn_rename = QPushButton("Rename")
        btn_rename.clicked.connect(self.rename)
        head.addWidget(self.lbl_name); head.addWidget(btn_rename)
        head.addStretch()
        self.lbl_step = QLabel()
        self.lbl_step.setStyleSheet("font-weight:bold;color:#e67e22;font-size:14px;")
        head.addWidget(self.lbl_step)
        root.addLayout(head)

        body = QHBoxLayout()

        left = QVBoxLayout()
        self.canvas = QLabel()
        self.canvas.setFixedSize(780, 580)
        self.canvas.setAlignment(Qt.AlignCenter)
        self.canvas.setStyleSheet("background:#1a1a1a;border:2px solid #444;")
        self.canvas.mousePressEvent = self.on_press
        self.canvas.mouseMoveEvent = self.on_move
        self.canvas.mouseReleaseEvent = self.on_release
        self.canvas.paintEvent = self.on_paint
        left.addWidget(self.canvas)

        nav = QHBoxLayout()
        self.btn_back = QPushButton("← Back")
        self.btn_back.clicked.connect(self.go_back)
        self.btn_redraw = QPushButton("Redraw")
        self.btn_redraw.clicked.connect(self.redraw)
        nav.addWidget(self.btn_back); nav.addWidget(self.btn_redraw); nav.addStretch()
        left.addLayout(nav)
        body.addLayout(left)

        self.right = QTabWidget()
        self.right.setFixedWidth(500)
        self.right.addTab(self.tab_step1(), "1. Product")
        self.right.addTab(self.tab_step2(), "2. Good / NG")
        self.right.addTab(self.tab_step3(), "3. NG Labels")
        self.right.addTab(self.tab_params(), "4. Match % Params")
        body.addWidget(self.right)
        root.addLayout(body)

        bot = QHBoxLayout()
        btn_cancel = QPushButton("Cancel")
        btn_cancel.setMinimumHeight(40); btn_cancel.clicked.connect(self.reject)
        self.btn_save = QPushButton("💾 Save to Database")
        self.btn_save.setMinimumHeight(40)
        self.btn_save.setStyleSheet("background:#27ae60;color:white;font-weight:bold;")
        self.btn_save.clicked.connect(self.save)
        bot.addWidget(btn_cancel); bot.addStretch(); bot.addWidget(self.btn_save)
        root.addLayout(bot)

    def tab_step1(self):
        w = QWidget(); v = QVBoxLayout(w)
        v.addWidget(QLabel("<b>Step 1 — Select the product</b>"))
        v.addWidget(QLabel("Drag a box around the whole unit on the canvas."))
        self.lbl_obj_status = QLabel("No product box yet.")
        self.lbl_obj_status.setStyleSheet("color:#c0392b;")
        v.addWidget(self.lbl_obj_status)
        self.sp_obj_percent = QDoubleSpinBox()
        self.sp_obj_percent.setRange(10, 100); self.sp_obj_percent.setValue(self.recipe.object_match_percent)
        self.sp_obj_percent.setSuffix(" %")
        f = QFormLayout()
        f.addRow("Min Match % (product present):", self.sp_obj_percent)
        v.addLayout(f)
        btn_next = QPushButton("Next → Good / NG")
        btn_next.setStyleSheet("background:#3498db;color:white;font-weight:bold;padding:8px;")
        btn_next.clicked.connect(lambda: self.goto_step(2))
        v.addStretch(); v.addWidget(btn_next)
        return w

    def tab_step2(self):
        w = QWidget(); v = QVBoxLayout(w)
        v.addWidget(QLabel("<b>Step 2 — Judge this sample</b>"))
        v.addWidget(QLabel("Is the current unit GOOD or NG?"))

        self.radio_good = QRadioButton("GOOD (no defect)")
        self.radio_ng = QRadioButton("NG (has defect)")

        grp = QButtonGroup(w)
        grp.addButton(self.radio_good)
        grp.addButton(self.radio_ng)

        v.addWidget(self.radio_good)
        v.addWidget(self.radio_ng)

        self.lbl_judge = QLabel("")
        self.lbl_judge.setStyleSheet("font-weight:bold;font-size:14px;")
        v.addWidget(self.lbl_judge)
        v.addStretch()

        self.btn_add_good_existing = QPushButton("Re-Use Existing NG Labels & Save as GOOD")
        self.btn_add_good_existing.setStyleSheet("background:#8e44ad;color:white;font-weight:bold;padding:8px;")
        self.btn_add_good_existing.clicked.connect(self.save_as_good_existing)
        self.btn_add_good_existing.setVisible(False)
        if self.is_edit:
            self.btn_add_good_existing.setVisible(True)

        v.addWidget(self.btn_add_good_existing)

        self.radio_good.toggled.connect(self.on_judgment)
        self.radio_ng.toggled.connect(self.on_judgment)

        return w

    def tab_step3(self):
        w = QWidget(); v = QVBoxLayout(w)
        v.addWidget(QLabel("<b>Step 3 — Label NG defects</b>"))
        hint = QLabel("Draw a box around each defect on the canvas.\n"
                      "Each region gets its own Match %.")
        hint.setStyleSheet("color:#c0392b;"); hint.setWordWrap(True)
        v.addWidget(hint)

        self.ng_table = QTableWidget(0, 4)
        self.ng_table.setHorizontalHeaderLabels(["Name", "Match %", "Enabled", "Samples"])
        self.ng_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.ng_table.itemSelectionChanged.connect(self.on_ng_select)
        self.ng_table.itemChanged.connect(self.on_table_item_changed)
        v.addWidget(self.ng_table)

        row = QHBoxLayout()
        self.btn_del = QPushButton("Delete Selected")
        self.btn_del.clicked.connect(self.delete_ng)
        row.addWidget(self.btn_del); v.addLayout(row)

        g = QGroupBox("Selected NG region")
        f = QFormLayout()
        self.lbl_ng_name = QLabel("-"); self.lbl_ng_name.setStyleSheet("font-weight:bold;color:#c0392b;")
        self.sp_ng_percent = QDoubleSpinBox()
        self.sp_ng_percent.setRange(10, 100); self.sp_ng_percent.setValue(60)
        self.sp_ng_percent.setSuffix(" %")
        self.sp_ng_percent.valueChanged.connect(self.on_ng_edit)
        f.addRow("Name:", self.lbl_ng_name)
        f.addRow("Match % (present):", self.sp_ng_percent)
        g.setLayout(f); v.addWidget(g)
        return w

    def tab_params(self):
        w = QWidget(); v = QVBoxLayout(w)
        v.addWidget(QLabel("<b>Global Match % parameters</b>"))
        self.sp_verdict = QDoubleSpinBox()
        self.sp_verdict.setRange(10, 100); self.sp_verdict.setValue(self.recipe.ng_match_percent)
        self.sp_verdict.setSuffix(" %")
        f = QFormLayout()
        f.addRow("If ANY NG region ≥ this % → NG:", self.sp_verdict)
        v.addLayout(f)
        note = QLabel(
            "Product is <b style='color:#27ae60'>GOOD</b> if:<br>"
            "• Product match ≥ required %, AND<br>"
            "• No NG region reaches its own Match %."
        ); note.setWordWrap(True)
        v.addWidget(note); v.addStretch()
        return w

    def goto_step(self, s):
        if s == 2 and self.obj_rect.isNull():
            QMessageBox.warning(self, "Missing", "Draw the product box first."); return
        self.step = s
        self.right.setCurrentIndex(s - 1)
        self.sync_step_ui()

    def go_back(self):
        if self.step > 1: self.goto_step(self.step - 1)

    def sync_step_ui(self):
        self.btn_back.setEnabled(self.step > 1)
        if self.step == 1:
            self.lbl_step.setText("STEP 1: Draw box around PRODUCT")
            self.lbl_obj_status.setText("Product box: " + ("OK" if not self.obj_rect.isNull() else "not set"))
            self.lbl_obj_status.setStyleSheet("color:" + ("#27ae60" if not self.obj_rect.isNull() else "#c0392b"))
        elif self.step == 2:
            self.lbl_step.setText("STEP 2: Judge Good / NG")
        elif self.step == 3:
            self.lbl_step.setText("STEP 3: Label NG defects")

    def on_judgment(self):
        if self.radio_good.isChecked():
            self.judgment = "GOOD"
            self.lbl_judge.setText("✔ GOOD")
            self.lbl_judge.setStyleSheet("color:#27ae60;")
        elif self.radio_ng.isChecked():
            self.judgment = "NG"
            self.lbl_judge.setText("✘ NG — draw defects on 'NG Labels' tab")
            self.lbl_judge.setStyleSheet("color:#c0392b;")
            self.right.setCurrentIndex(2); self.step = 3; self.sync_step_ui()

    def redraw(self):
        self.step = 1
        self.obj_rect = QRect()
        self.recipe.ng_regions.clear()
        self.pending_ng_crops.clear()
        self.refresh_ng_table()
        self.sync_step_ui()
        self.right.setCurrentIndex(0)
        self.update_canvas()

    def rename(self):
        n, ok = QInputDialog.getText(self, "Product Name", "Name:", text=self.recipe.name)
        if ok and n.strip():
            self.recipe.name = n.strip(); self.lbl_name.setText(n.strip())

    def update_canvas(self):
        h, w = self.frame.shape[:2]
        self.scale = min(780 / w, 580 / h)
        dw, dh = int(w * self.scale), int(h * self.scale)
        self.ox = (780 - dw) // 2; self.oy = (580 - dh) // 2
        rgb = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
        qi = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
        pm = QPixmap.fromImage(qi).scaled(dw, dh, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.bg = QPixmap(780, 580); self.bg.fill(QColor(26, 26, 26))
        p = QPainter(self.bg); p.drawPixmap(self.ox, self.oy, pm); p.end()
        self.canvas.update()

    def to_img(self, r):
        x = int((r.x() - self.ox) / self.scale)
        y = int((r.y() - self.oy) / self.scale)
        w = int(r.width() / self.scale); h = int(r.height() / self.scale)
        ih, iw = self.frame.shape[:2]
        x = max(0, min(x, iw - 1)); y = max(0, min(y, ih - 1))
        w = min(w, iw - x); h = min(h, ih - y)
        return QRect(x, y, w, h)

    def to_pic(self, r):
        return QRect(int(self.ox + r.x() * self.scale), int(self.oy + r.y() * self.scale),
                     int(r.width() * self.scale), int(r.height() * self.scale))

    def on_press(self, e):
        if e.button() != Qt.LeftButton: return
        if self.step == 2:
            QMessageBox.information(self, "Judge first", "Click GOOD or NG in tab 2 first."); return
        self.is_drag = True
        self.drag_start = e.pos(); self.drag_rect = QRect(e.pos(), e.pos())
        self.update_canvas()

    def on_move(self, e):
        if not self.is_drag: return
        self.drag_rect = QRect(self.drag_start, e.pos()).normalized()
        self.update_canvas()

    def on_release(self, e):
        if not self.is_drag: return
        self.is_drag = False
        if self.drag_rect.width() < 8 or self.drag_rect.height() < 8:
            self.drag_rect = QRect(); self.update_canvas(); return
        rect = self.to_img(self.drag_rect)
        self.drag_rect = QRect()
        if self.step == 1:
            self.obj_rect = rect
            self.sync_step_ui()
        elif self.step == 3:
            self.add_ng(rect)
        self.update_canvas()

    def on_paint(self, e):
        if not hasattr(self, "bg"): return
        p = QPainter(self.canvas); p.drawPixmap(0, 0, self.bg)
        if not self.obj_rect.isNull():
            p.setPen(QPen(QColor(0, 255, 0), 2))
            p.drawRect(self.to_pic(self.obj_rect))
            for ng in self.recipe.ng_regions:
                nx = self.obj_rect.x() + int(ng.rel_x * self.obj_rect.width())
                ny = self.obj_rect.y() + int(ng.rel_y * self.obj_rect.height())
                nw = int(ng.rel_width * self.obj_rect.width()); nh = int(ng.rel_height * self.obj_rect.height())
                pr = self.to_pic(QRect(nx, ny, nw, nh))
                c = QColor(255, 60, 60) if ng.enabled else QColor(120, 120, 120)
                p.setPen(QPen(c, 2)); p.drawRect(pr)
                p.setFont(QFont("Arial", 9, QFont.Bold))
                p.drawText(pr.topLeft() + QPoint(2, -4), f"{ng.ng_type}  {ng.match_percent:.0f}%")
        if not self.drag_rect.isNull():
            col = QColor(0, 255, 0) if self.step == 1 else QColor(255, 165, 0)
            p.setPen(QPen(col, 2, Qt.DashLine)); p.drawRect(self.drag_rect)
        p.end()

    def add_ng(self, rect):
        if self.obj_rect.isNull():
            QMessageBox.warning(self, "Wait", "Draw the product first."); return
        name, ok = QInputDialog.getText(self, "NG Label", "Name of defect:", text="Scratch")
        if not ok or not name.strip(): return

        rel_x = (rect.x() - self.obj_rect.x()) / self.obj_rect.width()
        rel_y = (rect.y() - self.obj_rect.y()) / self.obj_rect.height()
        rel_w = rect.width() / self.obj_rect.width()
        rel_h = rect.height() / self.obj_rect.height()

        ng = NgRegion(ng_type=name.strip(), rel_x=rel_x, rel_y=rel_y, rel_w=rel_w, rel_h=rel_h)
        ng.match_percent = self.sp_ng_percent.value()

        ax = self.obj_rect.x() + int(ng.rel_x * self.obj_rect.width())
        ay = self.obj_rect.y() + int(ng.rel_y * self.obj_rect.height())
        aw = max(4, int(ng.rel_width * self.obj_rect.width()))
        ah = max(4, int(ng.rel_height * self.obj_rect.height()))
        crop = self.frame[ay:ay+ah, ax:ax+aw]
        if crop.size > 0:
            self.pending_ng_crops.append((crop.copy(), ng.id))

        self.recipe.ng_regions.append(ng)
        self.refresh_ng_table()
        self.update_canvas()

    def refresh_ng_table(self):
        self.ng_table.blockSignals(True)
        self.ng_table.setRowCount(0)
        self.ng_table.setRowCount(len(self.recipe.ng_regions))
        for i, ng in enumerate(self.recipe.ng_regions):
            name_item = QTableWidgetItem(ng.ng_type)
            name_item.setFlags(name_item.flags() & ~Qt.ItemIsEditable)
            self.ng_table.setItem(i, 0, name_item)

            pct_item = QTableWidgetItem(f"{ng.match_percent:.0f}%")
            pct_item.setFlags(pct_item.flags() & ~Qt.ItemIsEditable)
            self.ng_table.setItem(i, 1, pct_item)

            chk = QTableWidgetItem(); chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            chk.setCheckState(Qt.Checked if ng.enabled else Qt.Unchecked)
            self.ng_table.setItem(i, 2, chk)

            s_item = QTableWidgetItem(str(len(ng.samples)))
            s_item.setFlags(s_item.flags() & ~Qt.ItemIsEditable)
            self.ng_table.setItem(i, 3, s_item)
        self.ng_table.blockSignals(False)

    def on_table_item_changed(self, item):
        if item.column() == 2:
            r = item.row()
            if 0 <= r < len(self.recipe.ng_regions):
                self.recipe.ng_regions[r].enabled = (item.checkState() == Qt.Checked)
                self.update_canvas()

    def on_ng_select(self):
        r = self.ng_table.currentRow()
        if 0 <= r < len(self.recipe.ng_regions):
            ng = self.recipe.ng_regions[r]
            self.lbl_ng_name.setText(ng.ng_type)
            self.sp_ng_percent.blockSignals(True)
            self.sp_ng_percent.setValue(ng.match_percent)
            self.sp_ng_percent.blockSignals(False)

    def on_ng_edit(self):
        r = self.ng_table.currentRow()
        if 0 <= r < len(self.recipe.ng_regions):
            self.recipe.ng_regions[r].match_percent = self.sp_ng_percent.value()
            self.refresh_ng_table()

    def delete_ng(self):
        r = self.ng_table.currentRow()
        if 0 <= r < len(self.recipe.ng_regions):
            removed = self.recipe.ng_regions.pop(r)
            self.pending_ng_crops = [(c, i) for (c, i) in self.pending_ng_crops if i != removed.id]
            self.refresh_ng_table()
            self.update_canvas()

    def save_as_good_existing(self):
        if self.obj_rect.isNull():
            QMessageBox.warning(self, "Missing", "Product box is not found."); return
        self.pending_ng_crops.clear()
        d = self.store._dir(self.recipe.id)
        prod_crop = self.frame[self.obj_rect.y():self.obj_rect.y() + self.obj_rect.height(),
                               self.obj_rect.x():self.obj_rect.x() + self.obj_rect.width()]
        self.recipe.object_height, self.recipe.object_width = prod_crop.shape[:2]
        next_idx = len(self.recipe.object_samples)
        fname = f"product_{next_idx}.png"
        cv2.imwrite(os.path.join(d, fname), prod_crop)
        self.recipe.object_samples.append(fname)
        self.store.save(self.recipe)
        self.saved.emit(self.recipe)
        QMessageBox.information(self, "Saved", "Added as GOOD sample. NG regions retained.")
        self.accept()

    def save(self):
        if self.obj_rect.isNull():
            QMessageBox.warning(self, "Missing", "Draw the product box (Step 1)."); return
        if self.judgment is None:
            QMessageBox.warning(self, "Missing", "Judge GOOD or NG (Step 2)."); return
        if self.judgment == "NG" and not self.recipe.ng_regions:
            QMessageBox.warning(self, "Missing", "You marked NG — label at least one defect."); return

        d = self.store._dir(self.recipe.id)
        prod_crop = self.frame[self.obj_rect.y():self.obj_rect.y() + self.obj_rect.height(),
                               self.obj_rect.x():self.obj_rect.x() + self.obj_rect.width()]
        self.recipe.object_height, self.recipe.object_width = prod_crop.shape[:2]

        next_idx = len(self.recipe.object_samples)
        fname = f"product_{next_idx}.png"
        cv2.imwrite(os.path.join(d, fname), prod_crop)
        self.recipe.object_samples.append(fname)

        for crop, ng_id in self.pending_ng_crops:
            ng = next((n for n in self.recipe.ng_regions if n.id == ng_id), None)
            if ng is None: continue
            idx = len(ng.samples)
            fname = f"ng_{ng.id}_{idx}.png"
            cv2.imwrite(os.path.join(d, fname), crop)
            ng.samples.append(fname)

        self.recipe.object_match_percent = self.sp_obj_percent.value()
        self.recipe.ng_match_percent = self.sp_verdict.value()
        for i, ng in enumerate(self.recipe.ng_regions):
            chk = self.ng_table.item(i, 2)
            if chk: ng.enabled = (chk.checkState() == Qt.Checked)

        self.store.save(self.recipe)
        self.saved.emit(self.recipe)
        self.accept()


# ============================================================
# DETECTION ENGINE
# ============================================================
class DetectionEngine:
    _orb = cv2.ORB_create(nfeatures=1000)
    _bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    @staticmethod
    def average_gray_from_samples(img_dir, files):
        if not files: return None
        grays = []
        for f in files:
            p = os.path.join(img_dir, f)
            if not os.path.exists(p): continue
            im = cv2.imread(p)
            if im is None: continue
            grays.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        if not grays: return None
        h, w = grays[0].shape
        grays = [cv2.resize(g, (w, h)) for g in grays]
        return np.mean(np.stack(grays), axis=0).astype(np.uint8)

    @classmethod
    def template_match(cls, gray, tpl):
        if gray.shape[0] < tpl.shape[0] or gray.shape[1] < tpl.shape[1]:
            return 0.0, (0, 0), (tpl.shape[1], tpl.shape[0])

        res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)

        x, y = max_loc
        h, w = tpl.shape
        matched_area = gray[y:y+h, x:x+w]
        if matched_area.size > 0 and np.std(matched_area) < 10.0:
            return 0.0, (0, 0), (0, 0)

        return max(0.0, float(max_val)) * 100.0, max_loc, (tpl.shape[1], tpl.shape[0])

    @classmethod
    def orb_match(cls, gray, tpl):
        kp1, des1 = cls._orb.detectAndCompute(tpl, None)
        kp2, des2 = cls._orb.detectAndCompute(gray, None)
        if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
            return 0.0, None

        matches = cls._bf.knnMatch(des1, des2, k=2)
        good = []
        for m, n in matches:
            if m.distance < 0.75 * n.distance:
                good.append(m)

        confidence = min(100.0, (len(good) / max(10, len(kp1))) * 100.0)

        if len(good) < 8:
            return confidence, None

        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if H is None:
            return confidence, None

        h, w = tpl.shape
        corners = np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)
        try:
            projected = cv2.perspectiveTransform(corners, H)
        except cv2.error:
            return confidence, None
        x, y, ww, hh = cv2.boundingRect(projected)
        if ww <= 0 or hh <= 0 or ww > gray.shape[1] * 1.5 or hh > gray.shape[0] * 1.5:
            return confidence, None
        return confidence, (x, y, ww, hh)

    @classmethod
    def inspect(cls, frame, recipe, img_dir):
        result = {
            "verdict": "NO OBJECT",
            "object_rect": None,
            "object_percent": 0.0,
            "method": "-",
            "ng_hits": [],
            "reports": [],
            "annotated": frame.copy(),
        }
        if recipe is None:
            result["reports"].append("No recipe selected")
            return result

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        prod_tpl = cls.average_gray_from_samples(img_dir, recipe.object_samples)
        if prod_tpl is None:
            result["reports"].append(f"No product samples found for '{recipe.name}'")
            return result

        tm_pct, tm_loc, (tw, th) = cls.template_match(gray, prod_tpl)
        orb_pct, orb_rect = cls.orb_match(gray, prod_tpl)

        if tm_pct >= recipe.object_match_percent:
            product_percent = tm_pct
            dx, dy = tm_loc
            dw, dh = tw, th
            method = "Template"
        elif orb_pct >= recipe.object_match_percent and orb_rect is not None:
            product_percent = orb_pct
            dx, dy, dw, dh = orb_rect
            method = "ORB"
        else:
            best = max(tm_pct, orb_pct)
            result["object_percent"] = best
            result["method"] = "Template" if tm_pct > orb_pct else "ORB"
            result["reports"].append(
                f"Product '{recipe.name}' NOT FOUND.\n"
                f"Template: {tm_pct:.1f}% | ORB: {orb_pct:.1f}% "
                f"(Need ≥ {recipe.object_match_percent:.0f}%)")
            cv2.putText(result["annotated"], "NO OBJECT", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (128, 128, 128), 2)
            return result

        result["object_rect"] = (dx, dy, dw, dh)
        result["object_percent"] = product_percent
        result["method"] = method
        result["reports"].append(
            f"Product '{recipe.name}' found ({method}): {product_percent:.1f}% ✔")

        any_ng = False
        for ng in recipe.ng_regions:
            if not ng.enabled or not ng.samples: continue
            ng_tpl = cls.average_gray_from_samples(img_dir, ng.samples)
            if ng_tpl is None: continue

            nx = dx + int(ng.rel_x * dw)
            ny = dy + int(ng.rel_y * dh)
            nw = max(8, int(ng.rel_width * dw))
            nh = max(8, int(ng.rel_height * dh))

            px = max(6, nw // 4); py = max(6, nh // 4)
            sx = max(0, nx - px); sy = max(0, ny - py)
            sw = min(gray.shape[1] - sx, nw + px * 2)
            sh = min(gray.shape[0] - sy, nh + py * 2)
            if sw < 10 or sh < 10: continue
            search = gray[sy:sy + sh, sx:sx + sw]

            tm_ng, tm_ng_loc, (ntw, nth) = cls.template_match(search, ng_tpl)
            orb_ng, _ = cls.orb_match(search, ng_tpl)
            ng_percent = max(tm_ng, orb_ng)

            triggered = ng_percent >= ng.match_percent
            if triggered: any_ng = True

            if tm_ng >= orb_ng:
                rx, ry, rw, rh = sx + tm_ng_loc[0], sy + tm_ng_loc[1], ntw, nth
            else:
                rx, ry, rw, rh = sx, sy, sw, sh

            hit = {
                "name": ng.ng_type, "percent": ng_percent,
                "required": ng.match_percent, "trigger": triggered,
                "rect": (rx, ry, rw, rh),
            }
            result["ng_hits"].append(hit)
            result["reports"].append(
                f"NG '{ng.ng_type}': {ng_percent:.1f}% "
                f"{'(≥ ' + str(int(ng.match_percent)) + '%) ⚠' if triggered else 'ok'}")

        result["verdict"] = "NG" if any_ng else "GOOD"

        ann = result["annotated"]
        color = (0, 200, 0) if result["verdict"] == "GOOD" else (0, 0, 255)
        cv2.rectangle(ann, (dx, dy), (dx + dw, dy + dh), color, 2)

        text_y = max(15, dy - 10)
        cv2.putText(ann, f"{result['verdict']} — {recipe.name} ({product_percent:.0f}% {method})",
                    (dx, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        for hit in result["ng_hits"]:
            x, y, w, h = hit["rect"]
            c = (0, 0, 255) if hit["trigger"] else (0, 165, 255)
            cv2.rectangle(ann, (x, y), (x + w, y + h), c, 2)

            ng_text_y = max(15, y - 6)
            cv2.putText(ann, f"{hit['name']} {hit['percent']:.0f}%", (x, ng_text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)

        return result


# ============================================================
# MAIN WINDOW
# ============================================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Unit Appearance Inspector — Good / NG")
        self.setFixedSize(1200, 820)
        self.cap = None
        self.latest = None
        self.detecting = False
        self.counter = 0
        self.store = RecipeStore(os.getcwd())
        self.active = None

        # Load company logo once
        self.logo = self.load_logo(LOGO_PATH, LOGO_MAX_W, LOGO_MAX_H, LOGO_OPACITY)

        self.build_ui()
        self.refresh_list()
        self.load_cameras()
        self.timer = QTimer(); self.timer.timeout.connect(self.loop); self.timer.start(30)

    # ---------------- LOGO HELPERS ----------------
    def load_logo(self, path, max_w, max_h, opacity=1.0):
        """Load & pre-scale the logo. Returns None if missing."""
        if not os.path.exists(path):
            print(f"[logo] '{path}' not found — continuing without logo.")
            return None
        pm = QPixmap(path)
        if pm.isNull():
            print(f"[logo] Could not read '{path}'.")
            return None
        pm = pm.scaled(max_w, max_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        if opacity < 1.0:
            tmp = QPixmap(pm.size())
            tmp.fill(Qt.transparent)
            p = QPainter(tmp)
            p.setOpacity(opacity)
            p.drawPixmap(0, 0, pm)
            p.end()
            pm = tmp
        return pm

    def burn_logo(self, bgr, logo_path=LOGO_PATH, margin=LOGO_MARGIN):
        """Burn logo into the BGR frame (bottom-right). Handles alpha PNG."""
        if not os.path.exists(logo_path):
            return bgr
        logo = cv2.imread(logo_path, cv2.IMREAD_UNCHANGED)
        if logo is None:
            return bgr

        target_w = max(60, bgr.shape[1] // 8)
        scale = target_w / logo.shape[1]
        logo = cv2.resize(logo, (target_w, max(1, int(logo.shape[0] * scale))))

        x = bgr.shape[1] - logo.shape[1] - margin
        y = bgr.shape[0] - logo.shape[0] - margin
        h, w = logo.shape[:2]
        if x < 0 or y < 0:
            return bgr

        if logo.shape[2] == 4:  # RGBA
            alpha = logo[:, :, 3] / 255.0
            for c in range(3):
                bgr[y:y+h, x:x+w, c] = (
                    alpha * logo[:, :, c] +
                    (1 - alpha) * bgr[y:y+h, x:x+w, c]
                ).astype(np.uint8)
        else:
            bgr[y:y+h, x:x+w] = logo[:, :, :3]
        return bgr

    # ---------------- UI ----------------
    def build_ui(self):
        root = QWidget(); self.setCentralWidget(root)
        v = QVBoxLayout(root)

        top = QHBoxLayout()
        top.addWidget(QLabel("<h3>Unit Inspector</h3>"))
        top.addWidget(QLabel("Camera:"))
        self.cb_cam = QComboBox(); self.cb_cam.setMinimumWidth(140)
        self.btn_cam = QPushButton("Start Camera"); self.btn_cam.clicked.connect(self.start_camera)
        top.addWidget(self.cb_cam); top.addWidget(self.btn_cam)
        top.addSpacing(20)
        top.addWidget(QLabel("Product:"))
        self.cb_prod = QComboBox(); self.cb_prod.setMinimumWidth(220)
        self.cb_prod.currentIndexChanged.connect(self.on_combo_changed)
        top.addWidget(self.cb_prod)
        top.addStretch()
        self.lbl_verdict = QLabel("IDLE")
        self.lbl_verdict.setStyleSheet("font-size:24px;font-weight:bold;color:gray;"
                                       "background:#111;padding:6px 20px;border-radius:6px;")
        top.addWidget(self.lbl_verdict)
        v.addLayout(top)

        split = QSplitter(Qt.Horizontal)
        self.lbl_video = QLabel()
        self.lbl_video.setStyleSheet("background:#111;border:2px solid #333;")
        self.lbl_video.setAlignment(Qt.AlignCenter)
        self.lbl_video.setMinimumSize(720, 520)
        split.addWidget(self.lbl_video)

        right = QWidget(); rv = QVBoxLayout(right)
        g1 = QGroupBox("Registered Products")
        gl = QVBoxLayout(g1)
        self.list_products = QListWidget()
        self.list_products.itemClicked.connect(self.on_list_clicked)
        gl.addWidget(self.list_products)
        row = QHBoxLayout()
        self.btn_teach = QPushButton("+ Teach Product")
        self.btn_teach.clicked.connect(self.teach)
        self.btn_edit = QPushButton("Edit")
        self.btn_edit.clicked.connect(self.teach_existing)
        self.btn_del = QPushButton("Delete")
        self.btn_del.clicked.connect(self.delete_product)
        row.addWidget(self.btn_teach); row.addWidget(self.btn_edit); row.addWidget(self.btn_del)
        gl.addLayout(row); rv.addWidget(g1)

        g2 = QGroupBox("Detection Report")
        gl2 = QVBoxLayout(g2)
        self.txt_report = QTextEdit(); self.txt_report.setReadOnly(True)
        gl2.addWidget(self.txt_report); rv.addWidget(g2)
        split.addWidget(right); split.setSizes([720, 460])
        v.addWidget(split, stretch=1)

        bot = QHBoxLayout()
        self.btn_save_good = QPushButton("Save Good Sample")
        self.btn_save_good.clicked.connect(lambda: self.save_sample("Good"))
        self.btn_save_ng = QPushButton("Save NG Sample")
        self.btn_save_ng.clicked.connect(lambda: self.save_sample("NG"))
        self.btn_test = QPushButton("Test Frame")
        self.btn_test.setMinimumHeight(40); self.btn_test.clicked.connect(self.test_frame)
        self.btn_toggle = QPushButton("START DETECTION")
        self.btn_toggle.setMinimumHeight(40)
        self.btn_toggle.setStyleSheet("background:#2980b9;color:white;font-weight:bold;")
        self.btn_toggle.clicked.connect(self.toggle_detect)
        bot.addWidget(self.btn_save_good); bot.addWidget(self.btn_save_ng)
        bot.addStretch()
        bot.addWidget(self.btn_test); bot.addWidget(self.btn_toggle)

        # Small logo in the bottom bar (right side)
        self.lbl_logo_bar = QLabel()
        if self.logo is not None:
            small = self.logo.scaled(90, 40, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.lbl_logo_bar.setPixmap(small)
        self.lbl_logo_bar.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        bot.addSpacing(16)
        bot.addWidget(self.lbl_logo_bar)

        v.addLayout(bot)

    # ---------------- CAMERA ----------------
    def load_cameras(self):
        self.cb_cam.clear()
        for i in range(4):
            c = cv2.VideoCapture(i)
            if c.isOpened(): self.cb_cam.addItem(f"Camera {i}")
            c.release()

    def start_camera(self):
        if self.cap: self.cap.release()
        idx = self.cb_cam.currentIndex()
        if idx < 0: return
        self.cap = cv2.VideoCapture(idx)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    def loop(self):
        if not self.cap or not self.cap.isOpened(): return
        ret, frame = self.cap.read()
        if not ret: return
        self.latest = frame.copy()
        self.counter += 1
        disp = frame.copy()
        if self.detecting and self.counter % 3 == 0 and self.active:
            img_dir = self.store._dir(self.active.id)
            res = DetectionEngine.inspect(frame, self.active, img_dir)
            disp = res["annotated"]
            # burn logo into the annotated frame too (so exported images have it)
            disp = self.burn_logo(disp)
            self.show_verdict(res)
        self.show_image(disp)

    def show_image(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qi = QImage(rgb.data, w, h, w * ch, QImage.Format_RGB888)
        pm = QPixmap.fromImage(qi).scaled(
            self.lbl_video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )

        # Overlay logo on the displayed pixmap (bottom-right)
        if self.logo is not None:
            canvas = QPixmap(pm.size())
            canvas.fill(Qt.transparent)
            p = QPainter(canvas)
            p.drawPixmap(0, 0, pm)
            lx = canvas.width() - self.logo.width() - LOGO_MARGIN
            ly = canvas.height() - self.logo.height() - LOGO_MARGIN
            p.setOpacity(0.9)
            p.drawPixmap(lx, ly, self.logo)
            p.end()
            pm = canvas

        self.lbl_video.setPixmap(pm)

    def show_verdict(self, res):
        v = res["verdict"]
        if v == "GOOD":
            self.lbl_verdict.setText("GOOD")
            self.lbl_verdict.setStyleSheet("font-size:24px;font-weight:bold;color:white;"
                                           "background:#27ae60;padding:6px 20px;border-radius:6px;")
        elif v == "NG":
            self.lbl_verdict.setText("NG")
            self.lbl_verdict.setStyleSheet("font-size:24px;font-weight:bold;color:white;"
                                           "background:#c0392b;padding:6px 20px;border-radius:6px;")
            print("NG detected:", res["ng_hits"])
        else:
            self.lbl_verdict.setText("NO OBJECT")
            self.lbl_verdict.setStyleSheet("font-size:24px;font-weight:bold;color:gray;"
                                           "background:#111;padding:6px 20px;border-radius:6px;")
        self.txt_report.setPlainText("\n".join(res["reports"]))

    # ---------------- PRODUCT SELECTION ----------------
    def refresh_list(self):
        self.cb_prod.blockSignals(True)
        self.cb_prod.clear()
        self.list_products.clear()
        for r in self.store.recipes:
            self.cb_prod.addItem(r.name, r.id)
            self.list_products.addItem(f"{r.name}  |  {len(r.object_samples)} samples  |  "
                                       f"{len(r.ng_regions)} NG")
        self.cb_prod.blockSignals(False)

        if self.store.recipes:
            self.sync_selection(0)
        else:
            self.active = None

    def sync_selection(self, index):
        if not (0 <= index < len(self.store.recipes)):
            return

        self.active = self.store.recipes[index]

        self.cb_prod.blockSignals(True)
        self.cb_prod.setCurrentIndex(index)
        self.cb_prod.blockSignals(False)

        self.list_products.blockSignals(True)
        self.list_products.setCurrentRow(index)
        self.list_products.blockSignals(False)

        if self.detecting:
            self.lbl_verdict.setText(f"DETECTING {self.active.name}")
            self.lbl_verdict.setStyleSheet("font-size:24px;font-weight:bold;color:white;"
                                           "background:#f39c12;padding:6px 20px;border-radius:6px;")
            self.txt_report.clear()

    def on_combo_changed(self, i):
        self.sync_selection(i)

    def on_list_clicked(self, item):
        self.sync_selection(self.list_products.currentRow())

    # ---------------- TEACH ----------------
    def teach(self):
        if self.latest is None:
            QMessageBox.warning(self, "Wait", "Start the camera first."); return
        dlg = TeachForm(self.latest, self.store)
        dlg.saved.connect(self._after_save)
        dlg.exec_()

    def teach_existing(self):
        r = self.list_products.currentRow()
        if r < 0:
            QMessageBox.warning(self, "Select", "Select a product to edit."); return
        if self.latest is None:
            QMessageBox.warning(self, "Wait", "Start the camera first."); return
        dlg = TeachForm(self.latest, self.store, existing=self.store.recipes[r])
        dlg.saved.connect(self._after_save)
        dlg.exec_()

    def _after_save(self, recipe):
        self.refresh_list()
        for i, r in enumerate(self.store.recipes):
            if r.id == recipe.id:
                self.sync_selection(i)
                break
        QMessageBox.information(self, "Saved",
            f"'{recipe.name}' saved.\n"
            f"Product samples: {len(recipe.object_samples)}\n"
            f"NG regions: {len(recipe.ng_regions)}")

    def delete_product(self):
        r = self.list_products.currentRow()
        if r < 0: return
        rec = self.store.recipes[r]
        if QMessageBox.question(self, "Confirm", f"Delete '{rec.name}'?") == QMessageBox.Yes:
            self.store.delete(rec)
            self.refresh_list()

    # ---------------- DETECTION ----------------
    def toggle_detect(self):
        self.detecting = not self.detecting
        if self.detecting:
            self.btn_toggle.setText("STOP DETECTION")
            self.btn_toggle.setStyleSheet("background:#c0392b;color:white;font-weight:bold;")
        else:
            self.btn_toggle.setText("START DETECTION")
            self.btn_toggle.setStyleSheet("background:#2980b9;color:white;font-weight:bold;")
            self.lbl_verdict.setText("IDLE")
            self.lbl_verdict.setStyleSheet("font-size:24px;font-weight:bold;color:gray;"
                                           "background:#111;padding:6px 20px;border-radius:6px;")

    def test_frame(self):
        if self.latest is None or not self.active:
            QMessageBox.warning(self, "Wait", "Need camera + product."); return
        img_dir = self.store._dir(self.active.id)
        res = DetectionEngine.inspect(self.latest.copy(), self.active, img_dir)
        out = self.burn_logo(res["annotated"])
        self.show_image(out); self.show_verdict(res)

    def save_sample(self, label):
        if self.latest is None: return
        d = os.path.join("Dataset", "Samples", label); os.makedirs(d, exist_ok=True)
        p = os.path.join(d, f"{label}_{datetime.now().strftime('%H%M%S_%f')}.jpg")
        cv2.imwrite(p, self.latest)
        QMessageBox.information(self, "Saved", p)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = MainWindow(); w.show()
    sys.exit(app.exec_())