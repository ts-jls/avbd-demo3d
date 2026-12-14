/*
 * Copyright (c) 2026 Chris Giles
 *
 * Permission to use, copy, modify, distribute and sell this software
 * and its documentation for any purpose is hereby granted without fee,
 * provided that the above copyright notice appear in all copies.
 * Chris Giles makes no representations about the suitability
 * of this software for any purpose.
 * It is provided "as is" without express or implied warranty.
 */

#include "viewer_bridge.h"

#include <iomanip>
#include <sstream>
#include <string>

#if AVBD_ENABLE_VIEWER_BRIDGE && defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <charconv>
#include <cstdlib>
#include <cstring>

namespace
{
float elapsedMs(std::chrono::high_resolution_clock::time_point begin,
                std::chrono::high_resolution_clock::time_point end)
{
    return std::chrono::duration<float, std::milli>(end - begin).count();
}

SOCKET asSocket(uintptr_t value)
{
    return (SOCKET)value;
}

std::string trim(const std::string &value)
{
    size_t begin = value.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos)
        return "";
    size_t end = value.find_last_not_of(" \t\r\n");
    return value.substr(begin, end - begin + 1);
}

std::string lowerAscii(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c)
                   { return (char)std::tolower(c); });
    return value;
}

std::string headerValue(const std::string &request, const char *headerName)
{
    std::string header = lowerAscii(headerName);
    size_t lineBegin = 0;
    while (lineBegin < request.size())
    {
        size_t lineEnd = request.find("\r\n", lineBegin);
        if (lineEnd == std::string::npos)
            lineEnd = request.size();
        std::string line = request.substr(lineBegin, lineEnd - lineBegin);
        size_t colon = line.find(':');
        if (colon != std::string::npos && lowerAscii(trim(line.substr(0, colon))) == header)
            return trim(line.substr(colon + 1));
        lineBegin = lineEnd + 2;
    }
    return "";
}

uint32_t rol(uint32_t value, int bits)
{
    return (value << bits) | (value >> (32 - bits));
}

std::array<uint8_t, 20> sha1(const std::string &input)
{
    uint64_t bitLength = (uint64_t)input.size() * 8ull;
    std::vector<uint8_t> data(input.begin(), input.end());
    data.push_back(0x80);
    while ((data.size() % 64) != 56)
        data.push_back(0);
    for (int i = 7; i >= 0; --i)
        data.push_back((uint8_t)((bitLength >> (i * 8)) & 0xff));

    uint32_t h0 = 0x67452301;
    uint32_t h1 = 0xefcdab89;
    uint32_t h2 = 0x98badcfe;
    uint32_t h3 = 0x10325476;
    uint32_t h4 = 0xc3d2e1f0;

    for (size_t offset = 0; offset < data.size(); offset += 64)
    {
        uint32_t w[80] = {};
        for (int i = 0; i < 16; ++i)
        {
            size_t j = offset + i * 4;
            w[i] = ((uint32_t)data[j] << 24) |
                   ((uint32_t)data[j + 1] << 16) |
                   ((uint32_t)data[j + 2] << 8) |
                   (uint32_t)data[j + 3];
        }
        for (int i = 16; i < 80; ++i)
            w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);

        uint32_t a = h0;
        uint32_t b = h1;
        uint32_t c = h2;
        uint32_t d = h3;
        uint32_t e = h4;
        for (int i = 0; i < 80; ++i)
        {
            uint32_t f = 0;
            uint32_t k = 0;
            if (i < 20)
            {
                f = (b & c) | ((~b) & d);
                k = 0x5a827999;
            }
            else if (i < 40)
            {
                f = b ^ c ^ d;
                k = 0x6ed9eba1;
            }
            else if (i < 60)
            {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8f1bbcdc;
            }
            else
            {
                f = b ^ c ^ d;
                k = 0xca62c1d6;
            }
            uint32_t temp = rol(a, 5) + f + e + k + w[i];
            e = d;
            d = c;
            c = rol(b, 30);
            b = a;
            a = temp;
        }
        h0 += a;
        h1 += b;
        h2 += c;
        h3 += d;
        h4 += e;
    }

    std::array<uint8_t, 20> digest = {};
    uint32_t h[5] = {h0, h1, h2, h3, h4};
    for (int i = 0; i < 5; ++i)
    {
        digest[i * 4 + 0] = (uint8_t)((h[i] >> 24) & 0xff);
        digest[i * 4 + 1] = (uint8_t)((h[i] >> 16) & 0xff);
        digest[i * 4 + 2] = (uint8_t)((h[i] >> 8) & 0xff);
        digest[i * 4 + 3] = (uint8_t)(h[i] & 0xff);
    }
    return digest;
}

std::string base64(const uint8_t *data, size_t size)
{
    static const char *table = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((size + 2) / 3 * 4);
    for (size_t i = 0; i < size; i += 3)
    {
        uint32_t value = (uint32_t)data[i] << 16;
        if (i + 1 < size)
            value |= (uint32_t)data[i + 1] << 8;
        if (i + 2 < size)
            value |= (uint32_t)data[i + 2];
        out.push_back(table[(value >> 18) & 63]);
        out.push_back(table[(value >> 12) & 63]);
        out.push_back(i + 1 < size ? table[(value >> 6) & 63] : '=');
        out.push_back(i + 2 < size ? table[value & 63] : '=');
    }
    return out;
}

std::string webSocketAcceptKey(const std::string &key)
{
    std::string combined = key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    std::array<uint8_t, 20> digest = sha1(combined);
    return base64(digest.data(), digest.size());
}

bool sendAll(SOCKET socket, const uint8_t *data, size_t size)
{
    size_t sent = 0;
    while (sent < size)
    {
        int chunk = send(socket, (const char *)data + sent, (int)std::min<size_t>(size - sent, 16384), 0);
        if (chunk == SOCKET_ERROR)
        {
            int error = WSAGetLastError();
            if (error == WSAEWOULDBLOCK)
            {
                fd_set writeSet;
                FD_ZERO(&writeSet);
                FD_SET(socket, &writeSet);
                timeval timeout = {};
                timeout.tv_sec = 1;
                int ready = select(0, 0, &writeSet, 0, &timeout);
                if (ready > 0)
                    continue;
            }
            return false;
        }
        if (chunk <= 0)
            return false;
        sent += (size_t)chunk;
    }
    return true;
}

size_t wsHeaderSize(size_t payloadSize)
{
    return payloadSize < 126 ? 2 : (payloadSize <= 0xffff ? 4 : 10);
}

// Writes an unmasked single-frame header (FIN set) and returns its size.
size_t writeWsHeader(uint8_t *out, uint8_t opcode, size_t payloadSize)
{
    out[0] = (uint8_t)(0x80 | opcode);
    if (payloadSize < 126)
    {
        out[1] = (uint8_t)payloadSize;
        return 2;
    }
    if (payloadSize <= 0xffff)
    {
        out[1] = 126;
        out[2] = (uint8_t)((payloadSize >> 8) & 0xff);
        out[3] = (uint8_t)(payloadSize & 0xff);
        return 4;
    }
    out[1] = 127;
    uint64_t size = (uint64_t)payloadSize;
    for (int i = 0; i < 8; ++i)
        out[2 + i] = (uint8_t)((size >> ((7 - i) * 8)) & 0xff);
    return 10;
}

ViewerBridgeFrame makeTextFrame(const std::string &payload)
{
    auto frame = std::make_shared<std::vector<uint8_t>>(wsHeaderSize(payload.size()) + payload.size());
    size_t header = writeWsHeader(frame->data(), 0x1, payload.size());
    if (!payload.empty())
        std::memcpy(frame->data() + header, payload.data(), payload.size());
    return frame;
}

bool waitReadable(SOCKET socket, int timeoutMs)
{
    fd_set readSet;
    FD_ZERO(&readSet);
    FD_SET(socket, &readSet);
    timeval tv = {timeoutMs / 1000, (timeoutMs % 1000) * 1000};
    return select(0, &readSet, 0, 0, &tv) == 1;
}

// Reads exactly `bytes` from a non-blocking socket, waiting (bounded) for
// data mid-read. Once a frame header has started arriving, the rest of the
// frame is on the wire; a stall longer than the budget means a dead peer.
bool recvExact(SOCKET socket, uint8_t *out, size_t bytes, bool &closed)
{
    size_t offset = 0;
    int waits = 0;
    while (offset < bytes)
    {
        int chunk = recv(socket, (char *)out + offset, (int)(bytes - offset), 0);
        if (chunk > 0)
        {
            offset += (size_t)chunk;
            waits = 0;
            continue;
        }
        if (chunk == SOCKET_ERROR && WSAGetLastError() == WSAEWOULDBLOCK)
        {
            if (++waits > 40 || !waitReadable(socket, 250))
            {
                closed = true;
                return false;
            }
            continue;
        }
        closed = true;
        return false;
    }
    return true;
}

// Receives one complete text message, reassembling fragmented frames
// (browsers fragment large sends, e.g. mesh imports) and skipping
// interleaved ping/pong control frames. Returns false with closed=false
// when no message has started arriving.
bool receiveTextFrame(SOCKET socket, std::string &payload, bool &closed)
{
    closed = false;
    std::vector<uint8_t> message;
    bool textStarted = false;

    for (;;)
    {
        uint8_t header[2] = {};
        int received = recv(socket, (char *)header, 1, 0);
        if (received == SOCKET_ERROR)
        {
            if (WSAGetLastError() == WSAEWOULDBLOCK)
            {
                if (!textStarted)
                    return false; // nothing pending
                // Mid-message: continuation frames are still in flight.
                if (!waitReadable(socket, 250))
                {
                    closed = true;
                    return false;
                }
                continue;
            }
            closed = true;
            return false;
        }
        if (received == 0)
        {
            closed = true;
            return false;
        }
        if (!recvExact(socket, header + 1, 1, closed))
            return false;

        bool fin = (header[0] & 0x80) != 0;
        uint8_t opcode = header[0] & 0x0f;
        bool masked = (header[1] & 0x80) != 0;
        uint64_t length = header[1] & 0x7f;
        if (length == 126)
        {
            uint8_t ext[2] = {};
            if (!recvExact(socket, ext, 2, closed))
                return false;
            length = ((uint64_t)ext[0] << 8) | ext[1];
        }
        else if (length == 127)
        {
            uint8_t ext[8] = {};
            if (!recvExact(socket, ext, 8, closed))
                return false;
            length = 0;
            for (int i = 0; i < 8; ++i)
                length = (length << 8) | ext[i];
        }

        // Generous cap: mesh imports legitimately run to megabytes.
        const uint64_t maxMessage = 64ull * 1024 * 1024;
        if (length > maxMessage || (uint64_t)message.size() + length > maxMessage)
        {
            closed = true;
            return false;
        }

        uint8_t mask[4] = {};
        if (masked && !recvExact(socket, mask, 4, closed))
            return false;

        std::vector<uint8_t> data((size_t)length);
        if (length > 0 && !recvExact(socket, data.data(), (size_t)length, closed))
            return false;
        if (masked)
        {
            for (size_t i = 0; i < data.size(); ++i)
                data[i] ^= mask[i & 3];
        }

        if (opcode == 0x8)
        {
            closed = true;
            return false;
        }
        if (opcode == 0x9 || opcode == 0xA)
        {
            // Control frames may interleave with fragments; skip them.
            if (textStarted)
                continue;
            return false;
        }
        if (opcode == 0x1 && !textStarted)
        {
            textStarted = true;
            message = std::move(data);
        }
        else if (opcode == 0x0 && textStarted)
        {
            message.insert(message.end(), data.begin(), data.end());
        }
        else
        {
            // Binary inbound or stray continuation: not a command, drop it.
            return false;
        }

        if (fin)
        {
            payload.assign(message.begin(), message.end());
            return true;
        }
    }
}

// The bridge listens on loopback only, but any web page open in a local
// browser can still reach it, and the command channel resets scenes and
// imports meshes. Browsers always send Origin, so accept only pages served
// from this machine; non-browser clients (the smoke scripts) send none.
// AVBD_VIEWER_ALLOW_ORIGIN adds one exact origin, or "*" to disable the check.
bool originAllowed(const std::string &origin)
{
    if (origin.empty())
        return true;
    const char *extra = std::getenv("AVBD_VIEWER_ALLOW_ORIGIN");
    if (extra && (std::strcmp(extra, "*") == 0 || lowerAscii(extra) == lowerAscii(origin)))
        return true;
    std::string value = lowerAscii(origin);
    size_t scheme = value.find("://");
    if (scheme == std::string::npos)
        return false;
    std::string host = value.substr(scheme + 3);
    size_t slash = host.find('/');
    if (slash != std::string::npos)
        host.resize(slash);
    if (!host.empty() && host[0] == '[')
    {
        size_t close = host.find(']');
        host = close == std::string::npos ? std::string() : host.substr(0, close + 1);
    }
    else
    {
        size_t colon = host.find(':');
        if (colon != std::string::npos)
            host.resize(colon);
    }
    return host == "localhost" || host == "127.0.0.1" || host == "[::1]";
}

bool performHandshake(SOCKET client)
{
    std::string request;
    char buffer[1024];
    while (request.find("\r\n\r\n") == std::string::npos && request.size() < 8192)
    {
        int received = recv(client, buffer, sizeof(buffer), 0);
        if (received == SOCKET_ERROR && WSAGetLastError() == WSAEWOULDBLOCK)
        {
            // Accepted sockets inherit the listener's non-blocking mode, so
            // the request may simply not have arrived yet.
            if (!waitReadable(client, 1000))
                return false;
            continue;
        }
        if (received <= 0)
            return false;
        request.append(buffer, buffer + received);
    }

    std::string key = headerValue(request, "Sec-WebSocket-Key");
    if (key.empty())
        return false;
    if (!originAllowed(headerValue(request, "Origin")))
    {
        static const char forbidden[] = "HTTP/1.1 403 Forbidden\r\nConnection: close\r\nContent-Length: 0\r\n\r\n";
        sendAll(client, (const uint8_t *)forbidden, sizeof(forbidden) - 1);
        return false;
    }

    std::string response =
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Accept: " +
        webSocketAcceptKey(key) + "\r\n"
                                  "\r\n";
    return sendAll(client, (const uint8_t *)response.data(), response.size());
}

const char *shapeName(RigidShapeType type)
{
    switch (type)
    {
    case RIGID_SHAPE_BOX:
        return "box";
    case RIGID_SHAPE_SPHERE:
        return "sphere";
    case RIGID_SHAPE_CAPSULE:
        return "capsule";
    case RIGID_SHAPE_CYLINDER:
        return "cylinder";
    default:
        return "box";
    }
}

int materialIdForBody(const SimBodyData &body)
{
    if (body.mass <= 0.0f)
        return 0;

    switch (body.shape.type)
    {
    case RIGID_SHAPE_BOX:
        return 1;
    case RIGID_SHAPE_SPHERE:
        return 3;
    case RIGID_SHAPE_CYLINDER:
        return 4;
    case RIGID_SHAPE_CAPSULE:
        return 5;
    default:
        return 1;
    }
}

std::string jsonEscape(const char *text)
{
    std::string out;
    if (!text)
        return out;
    for (const char *c = text; *c; ++c)
    {
        if (*c == '"' || *c == '\\')
        {
            out.push_back('\\');
            out.push_back(*c);
        }
        else if (*c == '\n')
        {
            out += "\\n";
        }
        else if (*c == '\r')
        {
            out += "\\r";
        }
        else if (*c == '\t')
        {
            out += "\\t";
        }
        else if ((unsigned char)*c < 0x20)
        {
            char escaped[7];
            snprintf(escaped, sizeof(escaped), "\\u%04x", (unsigned char)*c);
            out += escaped;
        }
        else
        {
            out.push_back(*c);
        }
    }
    return out;
}

bool jsonStringField(const std::string &json, const char *name, std::string &value)
{
    std::string key = std::string("\"") + name + "\"";
    size_t keyPos = json.find(key);
    if (keyPos == std::string::npos)
        return false;
    size_t colon = json.find(':', keyPos + key.size());
    if (colon == std::string::npos)
        return false;
    size_t begin = json.find_first_not_of(" \t\r\n", colon + 1);
    if (begin == std::string::npos || json[begin] != '"')
        return false;
    std::string out;
    bool escape = false;
    for (size_t i = begin + 1; i < json.size(); ++i)
    {
        char c = json[i];
        if (escape)
        {
            out.push_back(c);
            escape = false;
        }
        else if (c == '\\')
        {
            escape = true;
        }
        else if (c == '"')
        {
            value = out;
            return true;
        }
        else
        {
            out.push_back(c);
        }
    }
    return false;
}

bool jsonBoolField(const std::string &json, const char *name, bool &value)
{
    std::string key = std::string("\"") + name + "\"";
    size_t keyPos = json.find(key);
    if (keyPos == std::string::npos)
        return false;
    size_t colon = json.find(':', keyPos + key.size());
    if (colon == std::string::npos)
        return false;
    size_t begin = json.find_first_not_of(" \t\r\n", colon + 1);
    if (begin == std::string::npos)
        return false;
    if (json.compare(begin, 4, "true") == 0)
    {
        value = true;
        return true;
    }
    if (json.compare(begin, 5, "false") == 0)
    {
        value = false;
        return true;
    }
    return false;
}

bool jsonNumberField(const std::string &json, const char *name, double &value)
{
    std::string key = std::string("\"") + name + "\"";
    size_t keyPos = json.find(key);
    if (keyPos == std::string::npos)
        return false;
    size_t colon = json.find(':', keyPos + key.size());
    if (colon == std::string::npos)
        return false;
    size_t begin = json.find_first_not_of(" \t\r\n", colon + 1);
    if (begin == std::string::npos)
        return false;
    char *end = 0;
    value = strtod(json.c_str() + begin, &end);
    return end != json.c_str() + begin;
}

bool jsonFloat3Field(const std::string &json, const char *name, float3 &value)
{
    std::string key = std::string("\"") + name + "\"";
    size_t keyPos = json.find(key);
    if (keyPos == std::string::npos)
        return false;
    size_t colon = json.find(':', keyPos + key.size());
    if (colon == std::string::npos)
        return false;
    size_t begin = json.find('[', colon + 1);
    if (begin == std::string::npos)
        return false;

    float values[3] = {0, 0, 0};
    const char *cursor = json.c_str() + begin + 1;
    for (int i = 0; i < 3; ++i)
    {
        while (*cursor == ' ' || *cursor == '\t' || *cursor == '\r' || *cursor == '\n' || *cursor == ',')
            ++cursor;
        char *end = 0;
        double parsed = strtod(cursor, &end);
        if (end == cursor)
            return false;
        values[i] = (float)parsed;
        cursor = end;
    }

    value = {values[0], values[1], values[2]};
    return true;
}

// Parses a JSON number array field of arbitrary length.
bool jsonNumberArrayField(const std::string &json, const char *name, std::vector<float> &out)
{
    std::string key = std::string("\"") + name + "\"";
    size_t keyPos = json.find(key);
    if (keyPos == std::string::npos)
        return false;
    size_t colon = json.find(':', keyPos + key.size());
    if (colon == std::string::npos)
        return false;
    size_t begin = json.find('[', colon + 1);
    if (begin == std::string::npos)
        return false;

    out.clear();
    const char *cursor = json.c_str() + begin + 1;
    for (;;)
    {
        while (*cursor == ' ' || *cursor == '\t' || *cursor == '\r' || *cursor == '\n' || *cursor == ',')
            ++cursor;
        if (*cursor == ']' || *cursor == '\0')
            break;
        char *end = 0;
        double parsed = strtod(cursor, &end);
        if (end == cursor)
            return false;
        out.push_back((float)parsed);
        cursor = end;
    }
    return true;
}

bool parseCommandJson(const std::string &json, SimulationCommand &command)
{
    std::string type;
    if (!jsonStringField(json, "type", type) || lowerAscii(type) != "command")
        return false;
    if (!jsonStringField(json, "command", command.command) || command.command.empty())
        return false;

    if (lowerAscii(command.command) == "importmesh")
    {
        jsonStringField(json, "name", command.meshName);
        jsonStringField(json, "mode", command.meshMode);
        std::vector<float> tris;
        if (!jsonNumberArrayField(json, "vertices", command.meshVertices) ||
            !jsonNumberArrayField(json, "triangles", tris))
            return false;
        command.meshTriangles.reserve(tris.size());
        for (float t : tris)
            command.meshTriangles.push_back((uint32_t)t);
        double spacing = 0.0, scale = 0.0;
        if (jsonNumberField(json, "spacing", spacing))
            command.meshSpacing = (float)spacing;
        if (jsonNumberField(json, "scale", scale) && scale > 0.0)
            command.meshScale = (float)scale;
        if (jsonFloat3Field(json, "position", command.meshPosition))
            command.hasMeshPosition = true;
        return true;
    }

    if (jsonStringField(json, "value", command.stringValue))
        return true;

    bool boolValue = false;
    if (jsonBoolField(json, "value", boolValue))
    {
        command.boolValue = boolValue;
        command.hasBool = true;
        return true;
    }

    double numberValue = 0.0;
    if (jsonNumberField(json, "value", numberValue))
    {
        command.numberValue = numberValue;
        command.hasNumber = true;
    }

    double bodyId = 0.0;
    if (jsonNumberField(json, "bodyId", bodyId))
    {
        command.bodyId = (uint32_t)bodyId;
        command.hasBodyId = true;
    }

    if (jsonFloat3Field(json, "localHit", command.localHit))
        command.hasLocalHit = true;
    if (jsonFloat3Field(json, "worldHit", command.worldHit))
        command.hasWorldHit = true;
    if (jsonFloat3Field(json, "worldTarget", command.worldTarget))
        command.hasWorldTarget = true;

    return true;
}

std::string makeStatusJson(const char *metricsText)
{
    std::ostringstream out;
    out << "{\"type\":\"status\",\"metrics\":\"" << jsonEscape(metricsText ? metricsText : "") << "\"}";
    return out.str();
}

// Appends a float as fixed-point with 5 decimals. std::to_chars is several
// times faster than an ostream here, and at thousands of bodies with 14
// floats each this function is the whole cost of serving a JSON client.
inline void appendFixed5(std::string &out, float value)
{
    char buffer[64];
    std::to_chars_result result = std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::fixed, 5);
    if (result.ec == std::errc())
        out.append(buffer, result.ptr);
    else
        out.push_back('0');
}

inline void appendUnsigned(std::string &out, uint64_t value)
{
    char buffer[24];
    std::to_chars_result result = std::to_chars(buffer, buffer + sizeof(buffer), value);
    out.append(buffer, result.ptr);
}

std::string makeSnapshotJson(const SimWorld &world, const char *sceneName, uint64_t frame)
{
    std::string out;
    out.reserve(256 + world.bodies.size() * 200);
    out += "{\"type\":\"snapshot\",\"version\":1,\"frame\":";
    appendUnsigned(out, frame);
    out += ",\"scene\":\"";
    out += jsonEscape(sceneName);
    out += "\",\"bodies\":[";
    bool first = true;
    for (size_t i = 0; i < world.bodies.size(); ++i)
    {
        const SimBodyData &body = world.bodies[i];
        if (!body.active)
            continue;
        if (!first)
            out.push_back(',');
        first = false;
        out += "{\"id\":";
        appendUnsigned(out, i);
        out += ",\"shape\":\"";
        out += shapeName(body.shape.type);
        out += "\",\"position\":[";
        appendFixed5(out, body.positionLin.x);
        out.push_back(',');
        appendFixed5(out, body.positionLin.y);
        out.push_back(',');
        appendFixed5(out, body.positionLin.z);
        out += "],\"rotation\":[";
        appendFixed5(out, body.positionAng.x);
        out.push_back(',');
        appendFixed5(out, body.positionAng.y);
        out.push_back(',');
        appendFixed5(out, body.positionAng.z);
        out.push_back(',');
        appendFixed5(out, body.positionAng.w);
        out += "],\"size\":[";
        appendFixed5(out, body.shape.size.x);
        out.push_back(',');
        appendFixed5(out, body.shape.size.y);
        out.push_back(',');
        appendFixed5(out, body.shape.size.z);
        out += "],\"radius\":";
        appendFixed5(out, body.shape.radius);
        out += ",\"halfLength\":";
        appendFixed5(out, body.shape.halfLength);
        out += body.mass > 0.0f ? ",\"dynamic\":true" : ",\"dynamic\":false";
        out += ",\"material\":";
        int material = materialIdForBody(body);
        if (material < 0)
        {
            out.push_back('-');
            material = -material;
        }
        appendUnsigned(out, (uint64_t)material);
        out.push_back('}');
    }
    out += "]}";
    return out;
}

// ---- Binary snapshots (protocol version 2) -------------------------------
// Header, 32 bytes, little-endian:
//   u32 magic 'AVBS', u32 version (2), u32 kind, u32 layoutId,
//   u64 frame, u32 bodyCount, u32 sceneBytes
// kind 0 = keyframe: scene name (padded to 4 bytes) then 64 bytes per body
//   (id, shape, material, dynamic, position xyz, rotation xyzw, size xyz,
//   radius, halfLength).
// kind 1 = pose: 28 bytes per body (position xyz, rotation xyzw) in the body
//   order of the keyframe with the same layoutId. Everything else about a
//   body is static, so steady-state frames carry less than half the bytes.
// Payloads stay 4-byte aligned so viewers can read them as Float32Array.
const uint32_t SNAPSHOT_MAGIC = 0x53425641u; // AVBS, little-endian.
const uint32_t SNAPSHOT_VERSION = 2;
const uint32_t SNAPSHOT_KIND_KEYFRAME = 0;
const uint32_t SNAPSHOT_KIND_POSE = 1;
const size_t SNAPSHOT_HEADER_BYTES = 32;
const size_t SNAPSHOT_KEY_BODY_BYTES = 64;
const size_t SNAPSHOT_POSE_BODY_BYTES = 28;

struct ByteWriter
{
    uint8_t *at;
    template <typename T>
    void put(const T &value)
    {
        std::memcpy(at, &value, sizeof(T));
        at += sizeof(T);
    }
};

// Hash of everything a pose frame does not carry. A change means viewers
// need a new keyframe.
uint64_t snapshotLayoutHash(const SimWorld &world, const char *sceneName, uint32_t &activeBodies)
{
    uint64_t h = 0xcbf29ce484222325ull;
    auto mix = [&h](uint32_t v)
    {
        h ^= v;
        h *= 0x100000001b3ull;
        h ^= h >> 29;
    };
    for (const char *c = sceneName ? sceneName : ""; *c; ++c)
        mix((uint8_t)*c);
    activeBodies = 0;
    for (size_t i = 0; i < world.bodies.size(); ++i)
    {
        const SimBodyData &body = world.bodies[i];
        if (!body.active)
            continue;
        activeBodies++;
        uint32_t f[5];
        std::memcpy(&f[0], &body.shape.size.x, 4);
        std::memcpy(&f[1], &body.shape.size.y, 4);
        std::memcpy(&f[2], &body.shape.size.z, 4);
        std::memcpy(&f[3], &body.shape.radius, 4);
        std::memcpy(&f[4], &body.shape.halfLength, 4);
        mix((uint32_t)i);
        mix((uint32_t)body.shape.type | ((uint32_t)materialIdForBody(body) << 8) | (body.mass > 0.0f ? 1u << 31 : 0u));
        for (uint32_t v : f)
            mix(v);
    }
    mix(activeBodies);
    return h;
}

ByteWriter beginSnapshotFrame(std::vector<uint8_t> &out, size_t payloadBytes, uint32_t kind, uint32_t layoutId,
                              uint64_t frame, uint32_t bodyCount, uint32_t sceneBytes)
{
    out.resize(wsHeaderSize(payloadBytes) + payloadBytes);
    ByteWriter w{out.data() + writeWsHeader(out.data(), 0x2, payloadBytes)};
    w.put(SNAPSHOT_MAGIC);
    w.put(SNAPSHOT_VERSION);
    w.put(kind);
    w.put(layoutId);
    w.put(frame);
    w.put(bodyCount);
    w.put(sceneBytes);
    return w;
}

// Both builders return complete WebSocket frames; *payloadBytes receives the
// snapshot size without the framing.
ViewerBridgeFrame makeSnapshotKeyframe(const SimWorld &world, const char *sceneName, uint64_t frame,
                                       uint32_t layoutId, uint32_t activeBodies, size_t *payloadBytes)
{
    std::string scene = sceneName ? sceneName : "";
    size_t scenePadded = (scene.size() + 3) & ~(size_t)3;
    size_t payload = SNAPSHOT_HEADER_BYTES + scenePadded + (size_t)activeBodies * SNAPSHOT_KEY_BODY_BYTES;
    auto out = std::make_shared<std::vector<uint8_t>>();
    ByteWriter w = beginSnapshotFrame(*out, payload, SNAPSHOT_KIND_KEYFRAME, layoutId, frame, activeBodies,
                                      (uint32_t)scene.size());
    std::memset(w.at, 0, scenePadded);
    if (!scene.empty())
        std::memcpy(w.at, scene.data(), scene.size());
    w.at += scenePadded;

    uint32_t written = 0;
    for (size_t i = 0; i < world.bodies.size() && written < activeBodies; ++i)
    {
        const SimBodyData &body = world.bodies[i];
        if (!body.active)
            continue;
        written++;
        w.put((uint32_t)i);
        w.put((uint32_t)body.shape.type);
        w.put((uint32_t)materialIdForBody(body));
        w.put((uint32_t)(body.mass > 0.0f ? 1u : 0u));
        w.put(body.positionLin.x);
        w.put(body.positionLin.y);
        w.put(body.positionLin.z);
        w.put(body.positionAng.x);
        w.put(body.positionAng.y);
        w.put(body.positionAng.z);
        w.put(body.positionAng.w);
        w.put(body.shape.size.x);
        w.put(body.shape.size.y);
        w.put(body.shape.size.z);
        w.put(body.shape.radius);
        w.put(body.shape.halfLength);
    }
    if (payloadBytes)
        *payloadBytes = payload;
    return out;
}

ViewerBridgeFrame makeSnapshotPose(const SimWorld &world, uint64_t frame, uint32_t layoutId,
                                   uint32_t activeBodies, size_t *payloadBytes)
{
    size_t payload = SNAPSHOT_HEADER_BYTES + (size_t)activeBodies * SNAPSHOT_POSE_BODY_BYTES;
    auto out = std::make_shared<std::vector<uint8_t>>();
    ByteWriter w = beginSnapshotFrame(*out, payload, SNAPSHOT_KIND_POSE, layoutId, frame, activeBodies, 0);
    uint32_t written = 0;
    for (size_t i = 0; i < world.bodies.size() && written < activeBodies; ++i)
    {
        const SimBodyData &body = world.bodies[i];
        if (!body.active)
            continue;
        written++;
        w.put(body.positionLin.x);
        w.put(body.positionLin.y);
        w.put(body.positionLin.z);
        w.put(body.positionAng.x);
        w.put(body.positionAng.y);
        w.put(body.positionAng.z);
        w.put(body.positionAng.w);
    }
    if (payloadBytes)
        *payloadBytes = payload;
    return out;
}

bool handleBridgeLocalCommand(const SimulationCommand &command, bool &binarySnapshots)
{
    std::string name = lowerAscii(command.command);
    if (name != "snapshotmode" && name != "setsnapshotmode" && name != "binarysnapshots")
        return false;

    if (!command.stringValue.empty())
    {
        std::string mode = lowerAscii(command.stringValue);
        binarySnapshots = mode == "binary" || mode == "bin" || mode == "1" || mode == "true";
        return true;
    }
    if (command.hasBool)
    {
        binarySnapshots = command.boolValue;
        return true;
    }
    return false;
}
}
#endif

ViewerBridge::ViewerBridge()
{
#if AVBD_ENABLE_VIEWER_BRIDGE && defined(_WIN32)
    running = false;
    clientCount = 0;
    listenSocket = (uintptr_t)INVALID_SOCKET;
    winsockStarted = false;
    metrics = ViewerBridgeStats{};
    layoutHash = 0;
    layoutId = 0;
    strcpy_s(status, "Viewer bridge stopped");
#endif
}

ViewerBridge::~ViewerBridge()
{
    stop();
}

bool ViewerBridge::start(uint16_t port)
{
#if AVBD_ENABLE_VIEWER_BRIDGE && defined(_WIN32)
    if (running)
        return true;
    setStatusText("Viewer bridge starting");
    running = true;
    startState = 0;
    serverThread = std::thread(&ViewerBridge::serverLoop, this, port);
    senderThread = std::thread(&ViewerBridge::senderLoop, this);
    // Wait for the listener so the caller learns about a port conflict
    // instead of running with a bridge nobody can reach.
    for (int i = 0; i < 3000 && startState == 0; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return startState == 1;
#else
    (void)port;
    return false;
#endif
}

void ViewerBridge::stop()
{
#if AVBD_ENABLE_VIEWER_BRIDGE && defined(_WIN32)
    // No early return on !running: a failed start (port in use) clears the
    // flag itself but leaves both threads to be woken and joined here, or
    // the destructor would terminate on a joinable thread.
    if (!serverThread.joinable() && !senderThread.joinable())
        return;
    running = false;
    SOCKET listener = asSocket(listenSocket);
    if (listener != INVALID_SOCKET)
        closesocket(listener);
    {
        // Take the lock so the sender cannot miss the wakeup between its
        // predicate check and its wait.
        std::lock_guard<std::mutex> lock(clientsMutex);
    }
    sendCv.notify_all();
    if (serverThread.joinable())
        serverThread.join();
    if (senderThread.joinable())
        senderThread.join();

    {
        std::lock_guard<std::mutex> lock(clientsMutex);
        for (const ViewerBridgeClient &client : clients)
            closesocket(asSocket(client.socket));
        clients.clear();
    }
    clientCount = 0;
    listenSocket = (uintptr_t)INVALID_SOCKET;
    if (winsockStarted)
    {
        WSACleanup();
        winsockStarted = false;
    }
    setStatusText("Viewer bridge stopped");
#endif
}

void ViewerBridge::broadcastSnapshot(const SimWorld &world, const char *sceneName, uint64_t frame, uint64_t worldVersion)
{
#if AVBD_ENABLE_VIEWER_BRIDGE && defined(_WIN32)
    if (!running || clientCount <= 0)
        return;

    auto serializeBegin = std::chrono::high_resolution_clock::now();
    bool needJson = false;
    bool needBinary = false;
    {
        std::lock_guard<std::mutex> lock(clientsMutex);
        for (const ViewerBridgeClient &client : clients)
        {
            // A client whose previous snapshot is still waiting for its
            // socket keeps that one; serializing another for it (JSON in
            // particular costs milliseconds) would be wasted sim-thread time.
            if (client.dead || client.latestSnapshot)
                continue;
            // Already holds this exact world state (paused simulation).
            if (worldVersion != 0 && client.sentWorldVersion == worldVersion)
                continue;
            if (client.binarySnapshots)
                needBinary = true;
            else
                needJson = true;
        }
    }

    if (!needJson && !needBinary)
        return;

    ViewerBridgeFrame jsonFrame;
    ViewerBridgeFrame poseFrame;
    ViewerBridgeFrame keyFrame;
    size_t jsonBytes = 0;
    size_t poseBytes = 0;
    size_t keyBytes = 0;
    uint32_t activeBodies = 0;
    if (needBinary)
    {
        uint64_t hash = snapshotLayoutHash(world, sceneName, activeBodies);
        if (layoutId == 0 || hash != layoutHash)
        {
            layoutHash = hash;
            if (++layoutId == 0)
                layoutId = 1;
        }
        bool needKey = false;
        {
            std::lock_guard<std::mutex> lock(clientsMutex);
            for (const ViewerBridgeClient &client : clients)
                if (!client.dead && !client.latestSnapshot && client.binarySnapshots &&
                    client.sentLayoutId != layoutId &&
                    (worldVersion == 0 || client.sentWorldVersion != worldVersion))
                    needKey = true;
        }
        poseFrame = makeSnapshotPose(world, frame, layoutId, activeBodies, &poseBytes);
        if (needKey)
            keyFrame = makeSnapshotKeyframe(world, sceneName, frame, layoutId, activeBodies, &keyBytes);
    }
    if (needJson)
    {
        std::string json = makeSnapshotJson(world, sceneName, frame);
        jsonBytes = json.size();
        jsonFrame = makeTextFrame(json);
    }
    float serializeMs = elapsedMs(serializeBegin, std::chrono::high_resolution_clock::now());

    // Hand the frames to the sender thread. Nothing here touches a socket,
    // so a slow or stalled viewer cannot hold up the simulation; it simply
    // misses the frames produced while its previous snapshot is unsent.
    auto sendBegin = std::chrono::high_resolution_clock::now();
    int queuedClients = 0;
    uint64_t dropped = 0;
    {
        std::lock_guard<std::mutex> lock(clientsMutex);
        for (ViewerBridgeClient &client : clients)
        {
            if (client.dead)
                continue;
            if (worldVersion != 0 && client.sentWorldVersion == worldVersion)
                continue;
            if (client.latestSnapshot)
            {
                dropped++;
                continue;
            }
            ViewerBridgeFrame next;
            uint32_t nextLayoutId = 0;
            if (!client.binarySnapshots)
            {
                next = jsonFrame;
            }
            else if (client.sentLayoutId == layoutId && poseFrame)
            {
                next = poseFrame;
            }
            else
            {
                // Needs a keyframe. A client that joined after the scan
                // above waits one frame for it.
                next = keyFrame;
                nextLayoutId = layoutId;
            }
            if (!next)
                continue;
            client.latestSnapshot = next;
            client.latestSnapshotLayoutId = nextLayoutId;
            client.sentWorldVersion = worldVersion;
            queuedClients++;
        }
    }
    sendCv.notify_one();
    float sendMs = elapsedMs(sendBegin, std::chrono::high_resolution_clock::now());
    if (needBinary || needJson)
    {
        uint64_t reportedBytes = needBinary ? (uint64_t)(keyFrame ? keyBytes : poseBytes) : (uint64_t)jsonBytes;
        updateSnapshotStats(reportedBytes, serializeMs, sendMs, queuedClients, 0);
    }
    if (dropped > 0)
    {
        std::lock_guard<std::mutex> lock(metricsMutex);
        metrics.droppedSnapshots += dropped;
    }
#else
    (void)world;
    (void)sceneName;
    (void)frame;
    (void)worldVersion;
#endif
}

void ViewerBridge::broadcastStatus(const char *metricsText)
{
#if AVBD_ENABLE_VIEWER_BRIDGE && defined(_WIN32)
    if (!running || clientCount <= 0)
        return;

    enqueueReliable(makeTextFrame(makeStatusJson(metricsText)));
    updateStatusStats();
#else
    (void)metricsText;
#endif
}

void ViewerBridge::broadcastText(const std::string &json)
{
#if AVBD_ENABLE_VIEWER_BRIDGE && defined(_WIN32)
    if (!running || clientCount <= 0)
        return;

    enqueueReliable(makeTextFrame(json));
#else
    (void)json;
#endif
}

bool ViewerBridge::pollCommand(SimulationCommand &command)
{
#if AVBD_ENABLE_VIEWER_BRIDGE && defined(_WIN32)
    std::lock_guard<std::mutex> lock(commandsMutex);
    if (commands.empty())
        return false;
    command = std::move(commands.front());
    commands.pop_front();
    return true;
#else
    (void)command;
    return false;
#endif
}

const char *ViewerBridge::statusText() const
{
#if AVBD_ENABLE_VIEWER_BRIDGE && defined(_WIN32)
    return status;
#else
    return "Viewer bridge disabled";
#endif
}

int ViewerBridge::clientCountValue() const
{
#if AVBD_ENABLE_VIEWER_BRIDGE && defined(_WIN32)
    return clientCount;
#else
    return 0;
#endif
}

ViewerBridgeStats ViewerBridge::statsSnapshot() const
{
#if AVBD_ENABLE_VIEWER_BRIDGE && defined(_WIN32)
    ViewerBridgeStats copy;
    {
        std::lock_guard<std::mutex> metricsLock(metricsMutex);
        copy = metrics;
    }
    copy.clients = clientCount;
    copy.binarySnapshotMode = 0;
    {
        std::lock_guard<std::mutex> clientsLock(clientsMutex);
        for (const ViewerBridgeClient &client : clients)
        {
            if (client.binarySnapshots)
            {
                copy.binarySnapshotMode = 1;
                break;
            }
        }
    }
    {
        std::lock_guard<std::mutex> commandLock(commandsMutex);
        copy.queuedCommands = (int)commands.size();
    }
    return copy;
#else
    return ViewerBridgeStats{};
#endif
}

#if AVBD_ENABLE_VIEWER_BRIDGE && defined(_WIN32)
void ViewerBridge::updateSnapshotStats(uint64_t bytes, float serializeMs, float sendMs, int sentClients, int failures)
{
    std::lock_guard<std::mutex> lock(metricsMutex);
    metrics.snapshotCount++;
    metrics.lastSnapshotBytes = bytes;
    metrics.totalSnapshotBytes += bytes;
    metrics.lastSerializeMs = serializeMs;
    metrics.lastSendMs = sendMs;
    metrics.lastSentClients = sentClients;
    metrics.sendFailures += failures;
    metrics.clients = clientCount;
    metrics.avgSerializeMs += (serializeMs - metrics.avgSerializeMs) / (float)metrics.snapshotCount;
    metrics.avgSendMs += (sendMs - metrics.avgSendMs) / (float)metrics.snapshotCount;
}

void ViewerBridge::updateStatusStats()
{
    std::lock_guard<std::mutex> lock(metricsMutex);
    metrics.statusCount++;
    metrics.clients = clientCount;
}

void ViewerBridge::setStatusText(const char *message)
{
    std::lock_guard<std::mutex> lock(statusMutex);
    strcpy_s(status, message ? message : "");
}

void ViewerBridge::serverLoop(uint16_t port)
{
    WSADATA data = {};
    if (WSAStartup(MAKEWORD(2, 2), &data) != 0)
    {
        running = false;
        setStatusText("Viewer bridge failed: WSAStartup");
        startState = 2;
        return;
    }
    winsockStarted = true;

    SOCKET listener = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    listenSocket = (uintptr_t)listener;
    if (listener == INVALID_SOCKET)
    {
        running = false;
        setStatusText("Viewer bridge failed: socket");
        startState = 2;
        return;
    }

    // Not SO_REUSEADDR: on Windows that lets a second server bind the same
    // port, and viewers then reach whichever process the OS happens to pick.
    BOOL exclusive = TRUE;
    setsockopt(listener, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char *)&exclusive, sizeof(exclusive));

    sockaddr_in address = {};
    address.sin_family = AF_INET;
    address.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &address.sin_addr);
    if (bind(listener, (sockaddr *)&address, sizeof(address)) == SOCKET_ERROR)
    {
        closesocket(listener);
        listenSocket = (uintptr_t)INVALID_SOCKET;
        running = false;
        char text[96];
        snprintf(text, sizeof(text), "Viewer bridge failed: 127.0.0.1:%u is already in use", (unsigned)port);
        setStatusText(text);
        startState = 2;
        return;
    }

    if (listen(listener, 4) == SOCKET_ERROR)
    {
        closesocket(listener);
        listenSocket = (uintptr_t)INVALID_SOCKET;
        running = false;
        setStatusText("Viewer bridge failed: listen");
        startState = 2;
        return;
    }

    u_long nonBlocking = 1;
    ioctlsocket(listener, FIONBIO, &nonBlocking);

    {
        char text[96];
        snprintf(text, sizeof(text), "Viewer bridge listening on ws://127.0.0.1:%u", (unsigned)port);
        setStatusText(text);
    }
    startState = 1;

    // This thread is the only one that adds, removes or closes client
    // sockets, so it can read from them without holding clientsMutex; the
    // sim and sender threads only flag a client dead and leave the reaping
    // to the loop below.
    auto markDead = [this](SOCKET socket)
    {
        std::lock_guard<std::mutex> lock(clientsMutex);
        for (ViewerBridgeClient &client : clients)
            if (asSocket(client.socket) == socket)
                client.dead = true;
    };

    std::vector<SOCKET> sockets;
    while (running)
    {
        SOCKET client = accept(listener, nullptr, nullptr);
        if (client != INVALID_SOCKET)
        {
            if (!performHandshake(client))
            {
                closesocket(client);
            }
            else
            {
                u_long clientNonBlocking = 1;
                ioctlsocket(client, FIONBIO, &clientNonBlocking);
                BOOL noDelay = TRUE;
                setsockopt(client, IPPROTO_TCP, TCP_NODELAY, (const char *)&noDelay, sizeof(noDelay));
                // Room for a few whole snapshots, so a frame normally leaves
                // in a single send() call.
                int sendBuffer = 4 * 1024 * 1024;
                setsockopt(client, SOL_SOCKET, SO_SNDBUF, (const char *)&sendBuffer, sizeof(sendBuffer));

                {
                    std::lock_guard<std::mutex> lock(clientsMutex);
                    ViewerBridgeClient entry;
                    entry.socket = (uintptr_t)client;
                    clients.push_back(std::move(entry));
                    clientCount = (int)clients.size();
                }
                setStatusText("Viewer bridge connected");
            }
        }

        // Reap dead clients and snapshot the socket list.
        sockets.clear();
        {
            std::lock_guard<std::mutex> lock(clientsMutex);
            for (size_t i = 0; i < clients.size();)
            {
                if (clients[i].dead)
                {
                    closesocket(asSocket(clients[i].socket));
                    clients.erase(clients.begin() + i);
                    continue;
                }
                sockets.push_back(asSocket(clients[i].socket));
                ++i;
            }
            clientCount = (int)clients.size();
        }

        for (SOCKET activeClient : sockets)
        {
            // Drain everything pending (bounded, so one chatty client cannot
            // starve the others). Receive and parse run unlocked: a mesh
            // import is megabytes of JSON.
            for (int drained = 0; drained < 64; ++drained)
            {
                std::string payload;
                bool closed = false;
                bool receivedFrame = receiveTextFrame(activeClient, payload, closed);
                if (closed)
                {
                    markDead(activeClient);
                    break;
                }
                if (!receivedFrame)
                    break;

                SimulationCommand command;
                if (parseCommandJson(payload, command))
                {
                    bool binaryMode = false;
                    if (handleBridgeLocalCommand(command, binaryMode))
                    {
                        std::lock_guard<std::mutex> lock(clientsMutex);
                        for (ViewerBridgeClient &entry : clients)
                        {
                            if (asSocket(entry.socket) != activeClient)
                                continue;
                            entry.binarySnapshots = binaryMode;
                            // Whatever is queued is in the old format, and a
                            // binary client must start from a keyframe.
                            entry.latestSnapshot.reset();
                            entry.latestSnapshotLayoutId = 0;
                            entry.sentLayoutId = 0;
                            entry.sentWorldVersion = 0;
                        }
                    }
                    else
                    {
                        std::lock_guard<std::mutex> commandLock(commandsMutex);
                        commands.push_back(std::move(command));
                    }
                }
                else if (payload.find("importMesh") != std::string::npos)
                {
                    // Don't leave the viewer waiting on a reply that will
                    // never come.
                    ViewerBridgeFrame reply = makeTextFrame(
                        "{\"type\":\"meshImport\",\"ok\":false,\"error\":\"command parse failed\"}");
                    {
                        std::lock_guard<std::mutex> lock(clientsMutex);
                        for (ViewerBridgeClient &entry : clients)
                            if (asSocket(entry.socket) == activeClient && !entry.dead)
                                entry.reliable.push_back(reply);
                    }
                    sendCv.notify_one();
                }
            }
        }

        // Sleep until a socket has something to read (or a short timeout,
        // which also bounds how long a dead client waits to be reaped).
        fd_set readSet;
        FD_ZERO(&readSet);
        FD_SET(listener, &readSet);
        for (size_t i = 0; i < sockets.size() && i + 1 < FD_SETSIZE; ++i)
            FD_SET(sockets[i], &readSet);
        timeval timeout = {0, 5000};
        if (select(0, &readSet, 0, 0, &timeout) == SOCKET_ERROR)
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}

void ViewerBridge::enqueueReliable(const ViewerBridgeFrame &frame)
{
    // A client that lets this many status/reply messages pile up is not
    // reading at all.
    const size_t maxQueued = 1024;
    {
        std::lock_guard<std::mutex> lock(clientsMutex);
        for (ViewerBridgeClient &client : clients)
        {
            if (client.dead)
                continue;
            if (client.reliable.size() >= maxQueued)
                client.dead = true;
            else
                client.reliable.push_back(frame);
        }
    }
    sendCv.notify_one();
}

// Owns every write to a client socket. Sockets are non-blocking, so all the
// send() calls below return immediately and holding clientsMutex across them
// never stalls the sim thread's enqueue for long.
void ViewerBridge::senderLoop()
{
    const auto stallLimit = std::chrono::seconds(5);
    int failures = 0;
    std::unique_lock<std::mutex> lock(clientsMutex);
    while (running)
    {
        bool blocked = false;
        auto now = std::chrono::steady_clock::now();
        for (ViewerBridgeClient &client : clients)
        {
            while (!client.dead)
            {
                if (!client.inflight)
                {
                    if (!client.reliable.empty())
                    {
                        client.inflight = std::move(client.reliable.front());
                        client.reliable.pop_front();
                    }
                    else if (client.latestSnapshot)
                    {
                        client.inflight = std::move(client.latestSnapshot);
                        client.latestSnapshot.reset();
                        if (client.latestSnapshotLayoutId != 0)
                            client.sentLayoutId = client.latestSnapshotLayoutId;
                        client.latestSnapshotLayoutId = 0;
                    }
                    else
                    {
                        break;
                    }
                    client.inflightOffset = 0;
                    client.stallBegin = now;
                }

                const std::vector<uint8_t> &data = *client.inflight;
                size_t remaining = data.size() - client.inflightOffset;
                int chunk = send(asSocket(client.socket), (const char *)data.data() + client.inflightOffset,
                                 (int)std::min<size_t>(remaining, (size_t)1 << 24), 0);
                if (chunk > 0)
                {
                    client.inflightOffset += (size_t)chunk;
                    client.stallBegin = now;
                    if (client.inflightOffset >= data.size())
                        client.inflight.reset();
                    continue;
                }
                if (chunk == SOCKET_ERROR && WSAGetLastError() == WSAEWOULDBLOCK && now - client.stallBegin < stallLimit)
                {
                    blocked = true; // socket buffer full: retry shortly
                    break;
                }
                client.dead = true; // error, or no progress for stallLimit
                failures++;
            }
        }

        if (failures > 0)
        {
            std::lock_guard<std::mutex> metricsLock(metricsMutex);
            metrics.sendFailures += failures;
            failures = 0;
        }

        if (blocked)
        {
            sendCv.wait_for(lock, std::chrono::milliseconds(2));
        }
        else
        {
            sendCv.wait(lock, [this]
            {
                if (!running)
                    return true;
                for (const ViewerBridgeClient &client : clients)
                    if (!client.dead && (!client.reliable.empty() || client.latestSnapshot))
                        return true;
                return false;
            });
        }
    }
}
#endif
