#pragma once

#include <stddef.h>
#include <stdint.h>

/*
 * 手势-主控串口协议 v1.0
 *
 * 帧结构（无转义，靠长度定界）：
 *   [0]     0xAA
 *   [1]     0x55
 *   [2]     LEN      仅 payload 长度，0..PROTO_MAX_PAYLOAD
 *   [3]     TYPE     消息类型
 *   [4..]   PAYLOAD  LEN 字节
 *   [4+LEN] SUM      (LEN + TYPE + payload) 累加和取低 8 位
 *   [5+LEN] 0x0D
 *   [6+LEN] 0x0A
 *
 * 总长度 = LEN + PROTO_FRAME_OVERHEAD
 */

#define PROTO_HEAD0 0xAA
#define PROTO_HEAD1 0x55
#define PROTO_TAIL0 0x0D
#define PROTO_TAIL1 0x0A

#define PROTO_MAX_PAYLOAD 32
#define PROTO_FRAME_OVERHEAD 7

/* 消息类型 */
#define PROTO_TYPE_GESTURE 0x10  /* OpenMV -> ESP32: gid, conf, seq */
#define PROTO_TYPE_STATUS 0x11   /* OpenMV -> ESP32: mode, fps, err */
#define PROTO_TYPE_ACK 0x12      /* OpenMV -> ESP32: ack_type, result, mode */
#define PROTO_TYPE_SET_MODE 0x20 /* ESP32 -> OpenMV: mode */
#define PROTO_TYPE_QUERY 0x21    /* ESP32 -> OpenMV: 无 payload */

/* 工作模式 */
#define PROTO_MODE_RUN 0x01   /* 持续识别执行模式 */
#define PROTO_MODE_CALIB 0x02 /* 录入标定模式 */

/* 手势 ID */
#define PROTO_GESTURE_NONE 0x00
#define PROTO_GESTURE_MIN 0x01
#define PROTO_GESTURE_MAX 0x0F

/* ACK 结果 */
#define PROTO_ACK_OK 0x00
#define PROTO_ACK_ERR 0x01

/* proto_feed() 返回值 */
#define PROTO_FEED_NONE 0
#define PROTO_FEED_READY 1
#define PROTO_FEED_ERR_LEN -1
#define PROTO_FEED_ERR_SUM -2
#define PROTO_FEED_ERR_TAIL -3

typedef struct {
    uint8_t type;
    uint8_t len;
    uint8_t payload[PROTO_MAX_PAYLOAD];
} proto_frame_t;

typedef struct {
    uint8_t state;
    uint8_t len;
    uint8_t type;
    uint8_t index;
    uint8_t sum;
    uint8_t payload[PROTO_MAX_PAYLOAD];

    uint32_t frames_ok;
    uint32_t err_len;
    uint32_t err_sum;
    uint32_t err_tail;
    uint32_t resync;
} proto_parser_t;

/* 复位解析器（保留统计计数） */
void proto_parser_init(proto_parser_t *p);

/*
 * 逐字节喂入解析器。
 * 返回 PROTO_FEED_READY 时 out 中为完整帧，其余返回值表示丢弃原因。
 */
int proto_feed(proto_parser_t *p, uint8_t byte, proto_frame_t *out);

/* 组帧，返回写入 out 的总字节数，参数非法或缓冲不足返回 0 */
size_t proto_build(uint8_t type, const uint8_t *payload, uint8_t len, uint8_t *out, size_t cap);

/* 计算校验和：LEN + TYPE + payload 的累加和低 8 位 */
uint8_t proto_sum(uint8_t type, const uint8_t *payload, uint8_t len);
