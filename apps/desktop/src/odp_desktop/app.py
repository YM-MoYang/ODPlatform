import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from odp_desktop.ui.main_window import MainWindow


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("ODPlatform Desktop")
    app.setOrganizationName("ODPlatform")
    app.setOrganizationDomain("odplatform.local")
    app.setAttribute(Qt.ApplicationAttribute.AA_UseHighDpiPixmaps, True)

    win = MainWindow()
    win.show()
    raise SystemExit(app.exec())


if __name__ == "__main__":
    main()

