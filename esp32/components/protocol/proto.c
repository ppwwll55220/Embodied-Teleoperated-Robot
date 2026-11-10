#include "proto.h"

#include <string.h>

enum { ST_H0 = 0, ST_H1, ST_LEN, ST_TYPE, ST_PAYLOAD, ST_SUM, ST_TAIL0, ST_TAIL1 };

static void parser_reset(proto_parser_t *p)
{
    p->state = ST_H0;
    p->len = 0;
    p->type = 0;
    p->index = 0;
    p->sum = 0;
}

void proto_parser_init(proto_parser_t *p)
{
    memset(p, 0, sizeof(*p));
    parser_reset(p);
}

uint8_t proto_sum(uint8_t type, const uint8_t *payload, uint8_t len)
{
    uint8_t sum = (uint8_t)(len + type);
    for (uint8_t i = 0; i < len; i++) {
        sum = (uint8_t)(sum + payload[i]);
    }
    return sum;
}

int proto_feed(proto_parser_t *p, uint8_t byte, proto_frame_t *out)
{
    switch (p->state) {
    case ST_H0:
        if (byte == PROTO_HEAD0) {
            p->state = ST_H1;
        }
        return PROTO_FEED_NONE;

    case ST_H1:
        if (byte == PROTO_HEAD1) {
            p->state = ST_LEN;
            return PROTO_FEED_NONE;
        }
        p->resync++;
        /* 连续的 0xAA 可能是新帧的起点，保留一次重同步机会 */
        p->state = (byte == PROTO_HEAD0) ? ST_H1 : ST_H0;
        return PROTO_FEED_NONE;

    case ST_LEN:
        if (byte > PROTO_MAX_PAYLOAD) {
            p->err_len++;
            parser_reset(p);
            return PROTO_FEED_ERR_LEN;
        }
        p->len = byte;
        p->sum = byte;
        p->index = 0;
        p->state = ST_TYPE;
        return PROTO_FEED_NONE;

    case ST_TYPE:
        p->type = byte;
        p->sum = (uint8_t)(p->sum + byte);
        p->state = (p->len > 0) ? ST_PAYLOAD : ST_SUM;
        return PROTO_FEED_NONE;

    case ST_PAYLOAD:
        p->payload[p->index++] = byte;
        p->sum = (uint8_t)(p->sum + byte);
        if (p->index >= p->len) {
            p->state = ST_SUM;
        }
        return PROTO_FEED_NONE;

    case ST_SUM:
        if (byte != p->sum) {
            p->err_sum++;
            parser_reset(p);
            return PROTO_FEED_ERR_SUM;
        }
        p->state = ST_TAIL0;
        return PROTO_FEED_NONE;

    case ST_TAIL0:
        if (byte != PROTO_TAIL0) {
            p->err_tail++;
            parser_reset(p);
            return PROTO_FEED_ERR_TAIL;
        }
        p->state = ST_TAIL1;
        return PROTO_FEED_NONE;

    case ST_TAIL1:
        if (byte != PROTO_TAIL1) {
            p->err_tail++;
            parser_reset(p);
            return PROTO_FEED_ERR_TAIL;
        }
        if (out) {
            out->type = p->type;
            out->len = p->len;
            memcpy(out->payload, p->payload, p->len);
        }
        p->frames_ok++;
        parser_reset(p);
        return PROTO_FEED_READY;

    default:
        parser_reset(p);
        return PROTO_FEED_NONE;
    }
}

size_t proto_build(uint8_t type, const uint8_t *payload, uint8_t len, uint8_t *out, size_t cap)
{
    if (!out || len > PROTO_MAX_PAYLOAD) {
        return 0;
    }
    const size_t total = (size_t)len + PROTO_FRAME_OVERHEAD;
    if (cap < total) {
        return 0;
    }

    size_t i = 0;
    out[i++] = PROTO_HEAD0;
    out[i++] = PROTO_HEAD1;
    out[i++] = len;
    out[i++] = type;
    for (uint8_t k = 0; k < len; k++) {
        out[i++] = payload[k];
    }
    out[i++] = proto_sum(type, payload, len);
    out[i++] = PROTO_TAIL0;
    out[i++] = PROTO_TAIL1;
    return i;
}
