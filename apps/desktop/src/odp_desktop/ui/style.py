APP_QSS = """
/* Dark professional theme (Qt StyleSheet) */
QWidget {
  font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
  color: #E8EEFB;
}

QMainWindow {
  background: #0B1220;
}

/* Sidebar */
#Sidebar {
  background: #0C172B;
  border-right: 1px solid rgba(255,255,255,0.10);
}

#BrandName {
  font-weight: 800;
  font-size: 14px;
}
#BrandDesc {
  color: rgba(233,241,255,0.60);
  font-size: 11px;
}

QToolButton[nav="true"] {
  text-align: left;
  padding: 10px 12px;
  border-radius: 12px;
  border: 1px solid transparent;
  color: rgba(233,241,255,0.70);
  background: transparent;
}
QToolButton[nav="true"]:hover {
  background: rgba(255,255,255,0.06);
  color: #E8EEFB;
}
QToolButton[nav="true"][active="true"] {
  background: rgba(79,124,255,0.18);
  border: 1px solid rgba(79,124,255,0.35);
  color: #E8EEFB;
}

/* Topbar */
#Topbar {
  background: rgba(255,255,255,0.04);
  border-bottom: 1px solid rgba(255,255,255,0.10);
}
#PageTitle {
  font-weight: 800;
}
#PageSubtitle {
  color: rgba(233,241,255,0.60);
  font-size: 11px;
}

/* Cards */
QFrame[card="true"] {
  background: #0F1A2E;
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 14px;
}
QLabel[cardTitle="true"] {
  font-weight: 800;
}
QLabel[muted="true"] {
  color: rgba(233,241,255,0.60);
}

/* Buttons */
QPushButton {
  padding: 9px 12px;
  border-radius: 12px;
  border: 1px solid rgba(79,124,255,0.45);
  background: rgba(79,124,255,0.92);
  font-weight: 700;
}
QPushButton:hover { background: rgba(79,124,255,1.00); }
QPushButton:pressed { background: rgba(79,124,255,0.78); }
QPushButton:disabled { opacity: 0.45; }

QPushButton[ghost="true"] {
  background: transparent;
  border: 1px solid rgba(255,255,255,0.10);
}
QPushButton[danger="true"] {
  background: rgba(255,92,92,0.90);
  border: 1px solid rgba(255,92,92,0.45);
}

QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
  background: rgba(255,255,255,0.03);
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 12px;
  padding: 8px 10px;
}
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus {
  border: 1px solid rgba(79,124,255,0.55);
}

QTableWidget {
  background: rgba(255,255,255,0.02);
  border: 1px solid rgba(255,255,255,0.10);
  border-radius: 12px;
  gridline-color: rgba(255,255,255,0.08);
}
QHeaderView::section {
  background: rgba(255,255,255,0.03);
  border: 0;
  padding: 8px 10px;
  color: rgba(233,241,255,0.70);
  font-weight: 700;
}

/* Legend */
QFrame[legend="true"] {
  background: rgba(255,255,255,0.02);
  border: 1px solid rgba(255,255,255,0.08);
  border-radius: 12px;
  padding: 10px 12px;
}
QFrame[legendChip="true"] {
  background: rgba(255,255,255,0.05);
  border: 1px solid rgba(255,255,255,0.06);
  border-radius: 8px;
  padding: 4px 8px;
}
"""

