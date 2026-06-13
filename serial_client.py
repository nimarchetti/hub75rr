import binascii
import deflate
import io
from machine import UART, Pin

_M0, _M1, _M2, _M3 = 0xde, 0xad, 0xbe, 0xef


class SerialClient:
    """Receive zlib-compressed RGB888 frames from Pi Zero over UART.

    Protocol: 4-byte magic (0xDEADBEEF) + 4-byte big-endian length +
    4-byte big-endian CRC32 (of the raw RGB888 frame) + 4-byte big-endian
    CRC32 of the two preceding fields (header CRC) + zlib frame.
    A bad header CRC means `length` is untrustworthy, so the frame is
    discarded without reading a payload and the stream is resynced.
    All intermediate buffers are pre-allocated — zero per-frame heap allocation
    (except the unavoidable ~200 B DeflateIO object) to prevent MicroPython GC pauses.
    """

    def __init__(self, baudrate=2_000_000):
        self._uart = UART(0, baudrate=baudrate, tx=Pin(16), rx=Pin(17), rxbuf=8192)
        self._bio  = io.BytesIO(bytearray(8192))  # reused decompress stream
        self._cmp  = bytearray(8000)              # reused compressed-data buffer
        self._mv   = memoryview(self._cmp)        # persistent memoryview into _cmp
        self._hdr  = bytearray(8)                 # length(4) + payload crc32(4), header-checked
        self._lbuf = memoryview(self._hdr)[0:4]   # length field — view into _hdr
        self._cbuf = memoryview(self._hdr)[4:8]   # payload crc32 field — view into _hdr
        self._hbuf = bytearray(4)                 # header crc32 buffer
        self._wbuf = bytearray(4)                 # sync sliding window
        self._obuf = bytearray(1)                 # single-byte read buffer
        print("serial_client: UART0 {}baud GP16(TX) GP17(RX)".format(baudrate))

    def _read_byte(self):
        ob = self._obuf
        while not self._uart.readinto(ob):
            pass
        return ob[0]

    def _read_into(self, mv, n):
        """Read exactly n bytes into pre-allocated memoryview slice."""
        pos = 0
        while pos < n:
            got = self._uart.readinto(mv[pos:n])
            if got:
                pos += got

    def _sync(self):
        """Slide a 4-byte window until the magic header is found."""
        w = self._wbuf
        for i in range(4):
            w[i] = self._read_byte()
        while w[0] != _M0 or w[1] != _M1 or w[2] != _M2 or w[3] != _M3:
            w[0] = w[1]; w[1] = w[2]; w[2] = w[3]; w[3] = self._read_byte()

    def fetch_into(self, pixels):
        """Block until a complete, header-valid frame arrives, decompress into pixels.

        Returns True if the decompressed payload's CRC32 matches, False if the
        payload is corrupt or fails to decompress (caller should discard `pixels`
        and keep showing the previous frame). Frames with a corrupt header are
        silently resynced and never returned.
        """
        while True:
            self._sync()
            self._read_into(self._lbuf, 4)
            self._read_into(self._cbuf, 4)
            self._read_into(memoryview(self._hbuf), 4)
            hb = self._hbuf
            expected_hcrc = hb[0] << 24 | hb[1] << 16 | hb[2] << 8 | hb[3]
            if binascii.crc32(self._hdr) & 0xffffffff != expected_hcrc:
                continue  # corrupt header — length is untrustworthy, resync
            lb = self._lbuf
            length = lb[0] << 24 | lb[1] << 16 | lb[2] << 8 | lb[3]
            if length > 8000:
                continue  # shouldn't happen once header crc passes; resync defensively
            cb = self._cbuf
            expected_crc = cb[0] << 24 | cb[1] << 16 | cb[2] << 8 | cb[3]
            break

        mv = self._mv
        self._read_into(mv, length)
        bio = self._bio
        bio.seek(0)
        bio.write(mv[:length])   # memoryview slice — no bytes copy allocation
        bio.seek(0)
        try:
            deflate.DeflateIO(bio, deflate.ZLIB).readinto(pixels)
        except Exception:
            return False  # corrupt compressed payload — framing stayed in sync
        return binascii.crc32(pixels) & 0xffffffff == expected_crc
