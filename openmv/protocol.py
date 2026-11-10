# 手势-主控串口协议 v1.0（OpenMV 侧实现）
#
# 帧结构：
#   0xAA 0x55 | LEN | TYPE | PAYLOAD(LEN) | SUM | 0x0D 0x0A
#   SUM = (LEN + TYPE + payload) 累加和低 8 位
#   总长度 = LEN + 7

HEAD0 = 0xAA
HEAD1 = 0x55
TAIL0 = 0x0D
TAIL1 = 0x0A
MAX_PAYLOAD = 32
FRAME_OVERHEAD = 7

TYPE_GESTURE = 0x10   # gid, conf, seq
TYPE_STATUS = 0x11    # mode, fps, err
TYPE_ACK = 0x12       # ack_type, result, mode
TYPE_SET_MODE = 0x20  # mode
TYPE_QUERY = 0x21

MODE_RUN = 0x01
MODE_CALIB = 0x02

ACK_OK = 0x00
ACK_ERR = 0x01


def checksum(msg_type, payload):
    total = (len(payload) + msg_type) & 0xFF
    for b in payload:
        total = (total + b) & 0xFF
    return total


def build(msg_type, payload=b""):
    if len(payload) > MAX_PAYLOAD:
        raise ValueError("payload 超过 32 字节")
    body = bytes([len(payload), msg_type]) + bytes(payload)
    return b"\xAA\x55" + body + bytes([checksum(msg_type, payload), TAIL0, TAIL1])


class Parser:
    """流式解帧状态机，任意切分的数据块都能正确处理"""

    S_H0, S_H1, S_LEN, S_TYPE, S_PAYLOAD, S_SUM, S_T0, S_T1 = range(8)

    def __init__(self):
        self.state = self.S_H0
        self.payload = bytearray()
        self.msg_type = 0
        self.length = 0
        self.total = 0
        self.frames_ok = 0
        self.err_len = 0
        self.err_sum = 0
        self.err_tail = 0
        self.resync = 0

    def reset(self):
        self.state = self.S_H0
        self.payload = bytearray()
        self.msg_type = 0
        self.length = 0
        self.total = 0

    def feed(self, data):
        """返回 [(type, payload_bytes), ...]"""
        out = []
        for byte in data:
            if self.state == self.S_H0:
                if byte == HEAD0:
                    self.state = self.S_H1

            elif self.state == self.S_H1:
                if byte == HEAD1:
                    self.state = self.S_LEN
                else:
                    self.resync += 1
                    self.state = self.S_H1 if byte == HEAD0 else self.S_H0

            elif self.state == self.S_LEN:
                if byte > MAX_PAYLOAD:
                    self.err_len += 1
                    self.reset()
                else:
                    self.length = byte
                    self.total = byte
                    self.payload = bytearray()
                    self.state = self.S_TYPE

            elif self.state == self.S_TYPE:
                self.msg_type = byte
                self.total = (self.total + byte) & 0xFF
                self.state = self.S_PAYLOAD if self.length else self.S_SUM

            elif self.state == self.S_PAYLOAD:
                self.payload.append(byte)
                self.total = (self.total + byte) & 0xFF
                if len(self.payload) >= self.length:
                    self.state = self.S_SUM

            elif self.state == self.S_SUM:
                if byte != self.total:
                    self.err_sum += 1
                    self.reset()
                else:
                    self.state = self.S_T0

            elif self.state == self.S_T0:
                if byte != TAIL0:
                    self.err_tail += 1
                    self.reset()
                else:
                    self.state = self.S_T1

            elif self.state == self.S_T1:
                if byte != TAIL1:
                    self.err_tail += 1
                    self.reset()
                else:
                    out.append((self.msg_type, bytes(self.payload)))
                    self.frames_ok += 1
                    self.reset()
        return out
