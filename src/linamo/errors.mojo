"""
The error kinds Linamo raises, re-exported from `decimo.errors`.

They are functions that return a plain `Error`, not types, so a caller catches
with `except e:` and reads the message.
"""

from decimo.errors import IndexError, ValueError, ZeroDivisionError
