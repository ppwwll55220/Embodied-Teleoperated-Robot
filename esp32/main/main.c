#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "driver/uart.h"
#include "esp_console.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "proto.h"

#define LINK_UART UART_NUM_2
#define LINK_TX_GPIO 17
#define LINK_RX_GPIO 16
#define LINK_BAUD 115200
#define LINK_BUF_SIZE 2048

static const char *TAG = "LINK";

static proto_parser_t s_parser;
static uint8_t s_mode = PROTO_MODE_RUN;

static const char *mode_name(uint8_t mode)
{
    switch (mode) {
    case PROTO_MODE_RUN:
        return "持续识别";
    case PROTO_MODE_CALIB:
        return "录入标定";
    default:
        return "未知";
    }
}

static void link_uart_init(void)
{
    const uart_config_t cfg = {
        .baud_rate = LINK_BAUD,
        .data_bits = UART_DATA_8_BITS,
        .parity = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };

    ESP_ERROR_CHECK(uart_driver_install(LINK_UART, LINK_BUF_SIZE, 0, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_param_config(LINK_UART, &cfg));
    ESP_ERROR_CHECK(uart_set_pin(LINK_UART, LINK_TX_GPIO, LINK_RX_GPIO, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE));
    uart_flush_input(LINK_UART);
}

static void log_frame(const proto_frame_t *frame)
{
    switch (frame->type) {
    case PROTO_TYPE_GESTURE:
        if (frame->len >= 3) {
            ESP_LOGI(TAG, "[RX] GESTURE gid=%u conf=%u%% seq=%u | ok=%" PRIu32,
                     (unsigned)frame->payload[0], (unsigned)frame->payload[1],
                     (unsigned)frame->payload[2], s_parser.frames_ok);
        } else {
            ESP_LOGW(TAG, "[RX] GESTURE 长度异常 len=%u", (unsigned)frame->len);
        }
        break;

    case PROTO_TYPE_STATUS:
        if (frame->len >= 3) {
            ESP_LOGI(TAG, "[RX] STATUS mode=0x%02X fps=%u err=%u | ok=%" PRIu32,
                     (unsigned)frame->payload[0], (unsigned)frame->payload[1],
                     (unsigned)frame->payload[2], s_parser.frames_ok);
        } else {
            ESP_LOGW(TAG, "[RX] STATUS 长度异常 len=%u", (unsigned)frame->len);
        }
        break;

    case PROTO_TYPE_ACK:
        if (frame->len >= 3) {
            ESP_LOGI(TAG, "[RX] ACK type=0x%02X result=%s mode=0x%02X(%s)",
                     (unsigned)frame->payload[0],
                     frame->payload[1] == PROTO_ACK_OK ? "OK" : "ERR",
                     (unsigned)frame->payload[2], mode_name(frame->payload[2]));
        } else {
            ESP_LOGW(TAG, "[RX] ACK 长度异常 len=%u", (unsigned)frame->len);
        }
        break;

    default:
        ESP_LOGW(TAG, "[RX] 未知类型 type=0x%02X len=%u", (unsigned)frame->type, (unsigned)frame->len);
        break;
    }
}

static void link_rx_task(void *arg)
{
    (void)arg;
    uint8_t chunk[128];
    proto_frame_t frame;

    while (true) {
        const int n = uart_read_bytes(LINK_UART, chunk, sizeof(chunk), pdMS_TO_TICKS(20));
        for (int i = 0; i < n; i++) {
            const int ret = proto_feed(&s_parser, chunk[i], &frame);
            if (ret == PROTO_FEED_READY) {
                log_frame(&frame);
            } else if (ret == PROTO_FEED_ERR_SUM) {
                ESP_LOGW(TAG, "[RX] 校验和错误，已丢弃（累计 %" PRIu32 "）", s_parser.err_sum);
            } else if (ret == PROTO_FEED_ERR_TAIL) {
                ESP_LOGW(TAG, "[RX] 帧尾错误，已丢弃（累计 %" PRIu32 "）", s_parser.err_tail);
            } else if (ret == PROTO_FEED_ERR_LEN) {
                ESP_LOGW(TAG, "[RX] 长度越界，已丢弃（累计 %" PRIu32 "）", s_parser.err_len);
            }
        }
    }
}

/* ---------------- 控制台命令 ---------------- */

static int cmd_mode(int argc, char **argv)
{
    if (argc != 2) {
        printf("用法: mode <1|2>   (1=持续识别, 2=录入标定)\n");
        return 1;
    }

    const int mode = atoi(argv[1]);
    if (mode != PROTO_MODE_RUN && mode != PROTO_MODE_CALIB) {
        printf("模式取值只能是 1 或 2\n");
        return 1;
    }

    const uint8_t payload[1] = {(uint8_t)mode};
    uint8_t frame[16];
    const size_t len = proto_build(PROTO_TYPE_SET_MODE, payload, 1, frame, sizeof(frame));
    if (len == 0) {
        printf("组帧失败\n");
        return 1;
    }

    uart_write_bytes(LINK_UART, (const char *)frame, len);
    uart_wait_tx_done(LINK_UART, pdMS_TO_TICKS(100));
    s_mode = (uint8_t)mode;

    printf("[TX] SET_MODE 0x%02X (%s)，共 %u 字节\n", s_mode, mode_name(s_mode), (unsigned)len);
    return 0;
}

static int cmd_query(int argc, char **argv)
{
    (void)argc;
    (void)argv;

    uint8_t frame[16];
    const size_t len = proto_build(PROTO_TYPE_QUERY, NULL, 0, frame, sizeof(frame));
    if (len == 0) {
        printf("组帧失败\n");
        return 1;
    }

    uart_write_bytes(LINK_UART, (const char *)frame, len);
    uart_wait_tx_done(LINK_UART, pdMS_TO_TICKS(100));
    printf("[TX] QUERY 0x21，共 %u 字节\n", (unsigned)len);
    return 0;
}

static int cmd_stat(int argc, char **argv)
{
    (void)argc;
    (void)argv;

    printf("当前模式: 0x%02X (%s)\n", s_mode, mode_name(s_mode));
    printf("有效帧  : %" PRIu32 "\n", s_parser.frames_ok);
    printf("校验错  : %" PRIu32 "\n", s_parser.err_sum);
    printf("帧尾错  : %" PRIu32 "\n", s_parser.err_tail);
    printf("长度错  : %" PRIu32 "\n", s_parser.err_len);
    printf("重同步  : %" PRIu32 "\n", s_parser.resync);
    return 0;
}

static uint32_t s_rand = 0x2545F491u;

static uint32_t rand_next(void)
{
    s_rand ^= s_rand << 13;
    s_rand ^= s_rand >> 17;
    s_rand ^= s_rand << 5;
    return s_rand;
}

/*
 * 离线自测：不依赖 OpenMV，验证协议层的组帧、流式解帧、抗干扰与错误拒收。
 */
static int cmd_selftest(int argc, char **argv)
{
    int rounds = (argc > 1) ? atoi(argv[1]) : 500;
    if (rounds <= 0) {
        rounds = 500;
    }

    static proto_parser_t parser;
    proto_frame_t frame;
    uint8_t buffer[80];

    proto_parser_init(&parser);

    int ok = 0;
    int mismatch = 0;

    for (int i = 0; i < rounds; i++) {
        const uint8_t payload[3] = {(uint8_t)(i % 6), (uint8_t)(60 + (i % 41)), (uint8_t)(i & 0xFF)};
        const size_t len = proto_build(PROTO_TYPE_GESTURE, payload, 3, buffer, sizeof(buffer));
        if (len == 0) {
            break;
        }

        /* 帧间掺入 0~2 个随机噪声字节，验证重同步能力 */
        const int junk = (int)(rand_next() % 3u);
        for (int k = 0; k < junk; k++) {
            proto_feed(&parser, (uint8_t)(rand_next() & 0xFFu), &frame);
        }

        for (size_t k = 0; k < len; k++) {
            const int ret = proto_feed(&parser, buffer[k], &frame);
            if (ret != PROTO_FEED_READY) {
                continue;
            }
            if (frame.type != PROTO_TYPE_GESTURE || frame.len != 3 ||
                memcmp(frame.payload, payload, 3) != 0) {
                mismatch++;
            } else {
                ok++;
            }
        }
    }

    /* 异常帧必须被拒收 */
    int rejected = 0;
    uint8_t bad[16];
    const uint8_t mode_payload[1] = {PROTO_MODE_RUN};
    size_t bad_len = proto_build(PROTO_TYPE_SET_MODE, mode_payload, 1, bad, sizeof(bad));

    proto_parser_init(&parser);
    bad[bad_len - 3] ^= 0xFF; /* 破坏校验和 */
    for (size_t k = 0; k < bad_len; k++) {
        if (proto_feed(&parser, bad[k], &frame) == PROTO_FEED_ERR_SUM) {
            rejected++;
        }
    }

    bad_len = proto_build(PROTO_TYPE_SET_MODE, mode_payload, 1, bad, sizeof(bad));
    bad[bad_len - 1] = 0x00; /* 破坏帧尾 */
    proto_parser_init(&parser);
    for (size_t k = 0; k < bad_len; k++) {
        if (proto_feed(&parser, bad[k], &frame) == PROTO_FEED_ERR_TAIL) {
            rejected++;
        }
    }

    proto_parser_init(&parser);
    const uint8_t over_len = (uint8_t)(PROTO_MAX_PAYLOAD + 1);
    if (proto_feed(&parser, PROTO_HEAD0, &frame) == PROTO_FEED_NONE &&
        proto_feed(&parser, PROTO_HEAD1, &frame) == PROTO_FEED_NONE &&
        proto_feed(&parser, over_len, &frame) == PROTO_FEED_ERR_LEN) {
        rejected++;
    }

    /* 纯随机噪声不允许被误判为合法帧 */
    int false_accept = 0;
    proto_parser_init(&parser);
    for (int i = 0; i < 4000; i++) {
        if (proto_feed(&parser, (uint8_t)(rand_next() & 0xFFu), &frame) == PROTO_FEED_READY) {
            false_accept++;
        }
    }

    printf("SELFTEST 帧数=%d 通过=%d 内容错=%d\n", rounds, ok, mismatch);
    printf("SELFTEST 异常拒收=%d/3 噪声误判=%d\n", rejected, false_accept);

    const bool pass = (ok == rounds) && (mismatch == 0) && (rejected == 3) && (false_accept == 0);
    printf("SELFTEST 结果: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

static void register_commands(void)
{
    const esp_console_cmd_t commands[] = {
        {.command = "mode",
         .help = "向 OpenMV 下发工作模式",
         .hint = "<1|2>",
         .func = &cmd_mode},
        {.command = "query",
         .help = "向 OpenMV 发送状态查询帧",
         .func = &cmd_query},
        {.command = "stat",
         .help = "打印链路收帧与错误统计",
         .func = &cmd_stat},
        {.command = "selftest",
         .help = "离线自测协议层（不需要 OpenMV）",
         .hint = "[帧数]",
         .func = &cmd_selftest},
    };

    for (size_t i = 0; i < sizeof(commands) / sizeof(commands[0]); i++) {
        ESP_ERROR_CHECK(esp_console_cmd_register(&commands[i]));
    }
}

void app_main(void)
{
    link_uart_init();
    proto_parser_init(&s_parser);

    xTaskCreate(link_rx_task, "link_rx", 4096, NULL, 10, NULL);

    esp_console_repl_t *repl = NULL;
    esp_console_repl_config_t repl_config = ESP_CONSOLE_REPL_CONFIG_DEFAULT();
    repl_config.prompt = "link>";
    repl_config.max_cmdline_length = 128;
    esp_console_dev_usb_serial_jtag_config_t hw_config = ESP_CONSOLE_DEV_USB_SERIAL_JTAG_CONFIG_DEFAULT();

    ESP_ERROR_CHECK(esp_console_new_repl_usb_serial_jtag(&hw_config, &repl_config, &repl));
    register_commands();
    ESP_ERROR_CHECK(esp_console_start_repl(repl));

    printf("\n=== 家电控制 M1: OpenMV <-> ESP32 链路 ===\n");
    printf("UART2  RX=GPIO%d  TX=GPIO%d  %d 8N1\n", LINK_RX_GPIO, LINK_TX_GPIO, LINK_BAUD);
    printf("命令: mode <1|2> / query / stat / selftest / help\n");
}
