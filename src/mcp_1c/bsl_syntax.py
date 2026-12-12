"""Mask BSL literals and comments when checking the execution boundary."""

import re

NON_CODE = re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:""|[^"])*"|\x27[^\x27\n]*\x27')


def mask(text):
    return NON_CODE.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), text)
