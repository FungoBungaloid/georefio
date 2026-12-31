"""Using windows the way a person does: only what is visible can be seen and clicked."""

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QTextDocumentFragment
from qgis.PyQt.QtTest import QTest
from qgis.PyQt.QtWidgets import QAbstractButton, QComboBox, QLabel, QWidget


def press(widget: QWidget, text: str) -> None:
    """Click the button with this text."""
    (button,) = [button for button in _visible(widget, QAbstractButton) if button.text() == text]
    assert button.isEnabled(), f"{text} is disabled"
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)  # unlike click(), it can move the focus, too


def follow(widget: QWidget, link: str) -> None:
    """Click a link in a text."""
    (label,) = [label for label in _visible(widget, QLabel) if f'href="{link}"' in label.text()]
    label.linkActivated.emit(link)


def choose(widget: QWidget, choice: str) -> None:
    """Pick an entry of the combo box that has it."""
    (box,) = [box for box in widget.findChildren(QComboBox) if box.isVisible() and box.findText(choice) >= 0]
    box.showPopup()
    box.hidePopup()
    box.setCurrentIndex(box.findText(choice))
    box.activated.emit(box.currentIndex())


def text_of(widget: QWidget) -> str:
    """Everything that is written on a widget."""
    texts = [_without_markup(label) for label in _visible(widget, QLabel)]
    return "\n".join(texts + [button.text() for button in _visible(widget, QAbstractButton)])


def _without_markup(label: QLabel) -> str:
    if label.textFormat() == Qt.TextFormat.PlainText or "<" not in label.text():
        return label.text()
    return QTextDocumentFragment.fromHtml(label.text()).toPlainText()


def _visible(widget: QWidget, kind: type) -> list:
    return [child for child in widget.findChildren(kind) if child.isVisible()]
