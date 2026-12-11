"""Standard-library XML reading that refuses DTDs and entities (stands in for defusedxml).

The material and style XML inside a .skp comes from an untrusted file, so a "billion laughs" or external-entity
payload must not be expanded: any document type declaration or entity declaration raises ``DefusedXmlException``.
"""
from __future__ import annotations

import xml.etree.ElementTree as _ET
from xml.parsers import expat as _expat

ParseError = _ET.ParseError
MAX_BYTES = 8 * 1024 * 1024


class DefusedXmlException(ValueError):
    """The XML uses a feature (DTD, entity) or size we refuse to handle."""


def _refuse(*_args):
    raise DefusedXmlException("XML with a DTD or entity declaration is not accepted")


def _qname(name):
    # expat with namespace_separator="}" gives "uri}local"; ElementTree wants "{uri}local"
    return "{" + name if "}" in name else name


def fromstring(data):
    """Parse XML bytes or text and return the root element."""
    if len(data) > MAX_BYTES:
        raise DefusedXmlException("XML is larger than %d bytes" % MAX_BYTES)
    builder = _ET.TreeBuilder()
    parser = _expat.ParserCreate(namespace_separator="}")
    parser.buffer_text = True
    parser.StartElementHandler = lambda name, attrs: builder.start(
        _qname(name), {_qname(k): v for k, v in attrs.items()})
    parser.EndElementHandler = lambda name: builder.end(_qname(name))
    parser.CharacterDataHandler = builder.data
    parser.StartDoctypeDeclHandler = _refuse
    parser.EntityDeclHandler = _refuse
    parser.UnparsedEntityDeclHandler = _refuse
    parser.ExternalEntityRefHandler = _refuse
    try:
        parser.Parse(data, True)
    except _expat.ExpatError as exc:
        raise ParseError(str(exc)) from None
    return builder.close()
