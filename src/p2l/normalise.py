import re
from datetime import datetime

def parse_amount(s, locale="IN"):
    """IN/MY/US: ',' groups, '.' decimal | ID (IDR): '.' and ',' both group | EU: '.' groups, ',' decimal"""
    if s is None:
        return None
    if isinstance(s, (int, float)):
        return float(s)
    s = str(s).strip()
    neg = s.startswith("-") or (s.startswith("(") and s.endswith(")"))
    s = re.sub(r"[^\d.,]", "", s).strip(".,")
    if not re.search(r"\d", s):
        return None
    try:
        if locale == "ID":
            v = float(re.sub(r"[.,]", "", s))
        elif locale == "EU":
            v = float(s.replace(".", "").replace(",", "."))
        else:
            v = float(s.replace(",", ""))
    except ValueError:
        return None
    return -v if neg else v

_ISO = ["%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d"]
_DMY = ["%d/%m/%Y", "%d/%m/%y", "%d-%m-%Y", "%d-%m-%y", "%d.%m.%Y", "%d.%m.%y", "%d %b %Y",
        "%d %B %Y", "%d-%b-%Y", "%d-%b-%y", "%d %b %y", "%d/%b/%Y", "%d%b%Y", "%d %b, %Y"]
_MDY = ["%m/%d/%Y", "%m/%d/%y", "%b %d, %Y", "%B %d, %Y", "%b %d %Y"]

def parse_date(s, locale="IN"):
    if not s:
        return None
    s = re.sub(r"\s+", " ", str(s).strip())
    order = _ISO + (_DMY + _MDY if locale in ("IN", "ID", "MY") else _MDY + _DMY)
    for f in order:
        try:
            return datetime.strptime(s, f).date().isoformat()
        except ValueError:
            continue
    for pat in _DATE_SUBSTR:                      # date inside longer text, e.g. '04/06/2018 12:30'
        m = re.search(pat, s, re.I)
        if m and m.group() != s:
            return parse_date(m.group(), locale)
    return None

_DATE_SUBSTR = [r"\d{4}[/.-]\d{1,2}[/.-]\d{1,2}", r"\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}",
                r"\d{1,2}[ -]?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[ ,-]*\d{2,4}"]

_SUFFIX = r"\b(sdn|bhd|pvt|private|ltd|limited|llp|inc|co|corp|plc|pt|tbk|enterprises?|trading)\b"

def norm_text(s):
    if not s:
        return ""
    s = re.sub(r"[^a-z0-9 ]", " ", str(s).lower())
    s = re.sub(_SUFFIX, " ", s)
    return re.sub(r"\s+", " ", s).strip()

if __name__ == "__main__":
    assert parse_amount("2,33,051.50", "IN") == 233051.50
    assert parse_amount("Rs. 450.00", "IN") == 450.0
    assert parse_amount("RM 9.00", "MY") == 9.0
    assert parse_amount("12.500", "ID") == 12500
    assert parse_amount("Rp. 1,250,000", "ID") == 1250000
    assert parse_amount("1.234,50", "EU") == 1234.5
    assert parse_amount("abc") is None
    assert parse_date("25/12/2018") == "2018-12-25"
    assert parse_date("14-03-18") == "2018-03-14"
    assert parse_date("05 JAN 2018") == "2018-01-05"
    assert parse_date("2018-03-14") == "2018-03-14"
    assert norm_text("MR D.I.Y. (JOHOR) SDN BHD") == "mr d i y johor"
    assert parse_date("04/06/2018 12:30:45") == "2018-06-04"
    assert parse_date("Date: 21-10-2017") == "2017-10-21"
    print("normalise tests passed")
