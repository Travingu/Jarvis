import time
import pyautogui
import pyperclip


def hotkey(*keys):
    """Press a keyboard shortcut. E.g. hotkey('ctrl', 'c')"""
    pyautogui.hotkey(*keys)


def press(key):
    """Press a single key."""
    pyautogui.press(key)


def typewrite(text):
    """Type a string of text."""
    pyautogui.typewrite(text, interval=0.05)


def paste_text(text):
    """Type text via clipboard paste — works reliably in browsers and supports all characters."""
    if not text:
        return
    try:
        old = pyperclip.paste()
    except Exception:
        old = ""
    pyperclip.copy(text)
    time.sleep(0.05)
    pyautogui.hotkey('ctrl', 'v')
    time.sleep(0.1)
    try:
        pyperclip.copy(old)
    except Exception:
        pass
