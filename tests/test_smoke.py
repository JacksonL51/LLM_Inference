import int4kit
from int4kit.quant import format as fmt


def test_version():
    assert int4kit.__version__


def test_format_constants():
    assert fmt.GROUP_SIZE == 128
    assert fmt.BITS == 4
