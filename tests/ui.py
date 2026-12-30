"""Using windows the way a person does: only what is visible can be seen and clicked."""

from qgis.PyQt.QtWidgets import QAbstractButton, QComboBox, QLabel, QWidget


def press(widget: QWidget, text: str) -> None:
    """Click the button with this text."""
    (button,) = [button for button in _visible(widget, QAbstractButton) if button.text() == text]
    assert button.isEnabled(), f"{text} is disabled"
    button.click()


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
    return "\n".join(part.text() for kind in (QLabel, QAbstractButton) for part in _visible(widget, kind))


def _visible(widget: QWidget, kind: type) -> list:
    return [child for child in widget.findChildren(kind) if child.isVisible()]
