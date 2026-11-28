"""
CampusPe AI/ML Internship Technical Assessment
Robust Zero-Dependency PDF Text Extractor

Extracts text from PDF documents using Python's standard library (`base64`, `zlib`, and `re`).
Supports:
- Uncompressed streams
- FlateDecode (zlib) streams
- ASCII85Decode (base64.a85decode) + FlateDecode streams
- Standard text operators: Tj, TJ, ', "
- Literal ASCII string fallbacks
- Third-party library fallback (pypdf/pdfminer) if available in caller's environment
"""

import re
import zlib
import base64
import io
from typing import Union


def _clean_pdf_string(s: str) -> str:
    """Unescapes standard PDF string literal representations."""
    s = s.replace(r"\n", "\n").replace(r"\r", "\r").replace(r"\t", "\t")
    s = s.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\")
    return s


def _extract_text_from_decoded_stream(stream_str: str) -> list:
    """Extracts text chunks from decoded PDF content stream."""
    chunks = []
    
    # 1. Tj operators: (string) Tj
    tj_pattern = re.compile(r"\((.*?)\)\s*Tj", re.DOTALL)
    for match in tj_pattern.finditer(stream_str):
        raw = match.group(1)
        cleaned = _clean_pdf_string(raw).strip()
        if cleaned:
            chunks.append(cleaned)
            
    # 2. TJ operators: [ (str1) -120 (str2) ] TJ
    tj_array_pattern = re.compile(r"\[(.*?)\]\s*TJ", re.DOTALL)
    inner_str_pattern = re.compile(r"\((.*?)\)", re.DOTALL)
    for match in tj_array_pattern.finditer(stream_str):
        arr_content = match.group(1)
        pieces = []
        for piece in inner_str_pattern.finditer(arr_content):
            pieces.append(_clean_pdf_string(piece.group(1)))
        line = "".join(pieces).strip()
        if line:
            chunks.append(line)
            
    # 3. Simple quoted strings inside text blocks: BT ... ET
    bt_et_blocks = re.findall(r"BT(.*?)ET", stream_str, re.DOTALL)
    for blk in bt_et_blocks:
        strs = re.findall(r"\((.*?)\)", blk, re.DOTALL)
        for st in strs:
            c = _clean_pdf_string(st).strip()
            if c and c not in chunks:
                chunks.append(c)
                
    return chunks


def extract_text_from_pdf_stream(data: bytes) -> str:
    text_chunks = []
    
    # Locate all objects with streams: obj ... <<...>> stream ... endstream
    obj_pattern = re.compile(rb"(\d+\s+\d+\s+obj.*?<<.*?>>)\s*stream[\r\n]*(.*?)endstream", re.DOTALL)
    
    matches = obj_pattern.findall(data)
    if not matches:
        simple_pattern = re.compile(rb"stream[\r\n]*(.*?)endstream", re.DOTALL)
        raw_streams = simple_pattern.findall(data)
        matches = [(b"", s) for s in raw_streams]
        
    for header, s_data in matches:
        s_data = s_data.strip()
        decoded_bytes = None
        
        # Check if ASCII85 encoded
        if b"ASCII85Decode" in header or s_data.endswith(b"~>"):
            try:
                clean_s = s_data
                if not clean_s.startswith(b"<~"):
                    clean_s = b"<~" + clean_s
                if not clean_s.endswith(b"~>"):
                    clean_s = clean_s + b"~>"
                s_data = base64.a85decode(clean_s, adobe=True)
            except Exception:
                try:
                    s_data = base64.a85decode(s_data)
                except Exception:
                    pass
                    
        # Check if FlateDecode compressed
        try:
            decoded_bytes = zlib.decompress(s_data)
        except Exception:
            try:
                decoded_bytes = zlib.decompress(s_data, -15)
            except Exception:
                decoded_bytes = s_data
                
        if decoded_bytes:
            stream_str = decoded_bytes.decode("latin1", errors="ignore")
            chunks = _extract_text_from_decoded_stream(stream_str)
            text_chunks.extend(chunks)
            
    # Also scan overall PDF for visible ASCII metadata and strings
    if len(text_chunks) < 3:
        strings = re.findall(r"\(([A-Za-z0-9\s.,;:\-_/@+()#]{4,})\)", data.decode("latin1", errors="ignore"))
        for st in strings:
            c = _clean_pdf_string(st).strip()
            if c and c not in text_chunks:
                text_chunks.append(c)
                
    full_text = "\n".join(text_chunks)
    full_text = re.sub(r"\n{3,}", "\n\n", full_text)
    return full_text.strip()


def extract_text_from_pdf(pdf_source: Union[str, bytes, io.BytesIO]) -> str:
    """
    Extracts text from a file path or file-like object.
    """
    try:
        import pypdf
        reader = pypdf.PdfReader(pdf_source)
        pages = [p.extract_text() or "" for p in reader.pages]
        extracted = "\n".join(pages).strip()
        if len(extracted) > 20:
            return extracted
    except Exception:
        pass
        
    if isinstance(pdf_source, str):
        with open(pdf_source, "rb") as f:
            data = f.read()
    elif isinstance(pdf_source, bytes):
        data = pdf_source
    elif hasattr(pdf_source, "read"):
        data = pdf_source.read()
    else:
        raise ValueError("Unsupported PDF source type.")
        
    return extract_text_from_pdf_stream(data)
