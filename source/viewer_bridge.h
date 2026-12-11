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

#pragma once

#include "simulation_command.h"
#include "solver.h"

#include <stdint.h>

#if AVBD_ENABLE_VIEWER_BRIDGE && defined(_WIN32)
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#endif

struct ViewerBridgeStats
{
    uint64_t snapshotCount;
    uint64_t statusCount;
    uint64_t lastSnapshotBytes;
    uint64_t totalSnapshotBytes;
    int binarySnapshotMode;
    float lastSerializeMs;
    float avgSerializeMs;
    float lastSendMs;
    float avgSendMs;
    int lastSentClients;
    int sendFailures;
    int clients;
    int queuedCommands;
    uint64_t droppedSnapshots; // frames a client missed because its previous one was still unsent
};

#if AVBD_ENABLE_VIEWER_BRIDGE && defined(_WIN32)
// A complete, already WebSocket-framed message shared between clients.
typedef std::shared_ptr<const std::vector<uint8_t>> ViewerBridgeFrame;

// Outbound state is guarded by ViewerBridge::clientsMutex. The sim thread
// only ever fills these slots; the sender thread owns the socket writes, so a
// slow viewer costs it dropped snapshots instead of stalling physics.
struct ViewerBridgeClient
{
    uintptr_t socket = 0;
    bool binarySnapshots = false;
    bool dead = false; // send failed or stalled; the server thread closes it

    // Layout id of the last keyframe handed to the socket (0 = none yet).
    // Pose-only frames are valid only against that layout.
    uint32_t sentLayoutId = 0;
    uint64_t sentWorldVersion = 0;

    ViewerBridgeFrame inflight; // partially written message
    size_t inflightOffset = 0;
    std::chrono::steady_clock::time_point stallBegin;

    std::deque<ViewerBridgeFrame> reliable; // status / replies: never dropped
    ViewerBridgeFrame latestSnapshot;       // one slot: refilled only once sent
    uint32_t latestSnapshotLayoutId = 0;    // nonzero when it is a keyframe
};
#endif

struct ViewerBridge
{
    ViewerBridge();
    ~ViewerBridge();

    bool start(uint16_t port);
    void stop();
    // worldVersion identifies the world state: a client that already holds
    // that version is skipped, so a paused simulation costs nothing per tick.
    // 0 means "always send".
    void broadcastSnapshot(const SimWorld &world, const char *sceneName, uint64_t frame, uint64_t worldVersion = 0);
    void broadcastStatus(const char *metricsText);
    void broadcastText(const std::string &json);
    bool pollCommand(SimulationCommand &command);
    const char *statusText() const;
    int clientCountValue() const;
    ViewerBridgeStats statsSnapshot() const;

#if AVBD_ENABLE_VIEWER_BRIDGE && defined(_WIN32)
    void serverLoop(uint16_t port);
    void senderLoop();
    void enqueueReliable(const ViewerBridgeFrame &frame);
    void setStatusText(const char *message);
    void updateSnapshotStats(uint64_t bytes, float serializeMs, float sendMs, int sentClients, int failures);
    void updateStatusStats();

    std::atomic<bool> running;
    std::atomic<int> clientCount;
    std::atomic<int> startState{0}; // 0 starting, 1 listening, 2 failed
    uintptr_t listenSocket;
    bool winsockStarted;
    std::thread serverThread;
    std::thread senderThread;
    std::condition_variable sendCv; // with clientsMutex
    mutable std::mutex statusMutex;
    mutable std::mutex clientsMutex;
    mutable std::mutex commandsMutex;
    mutable std::mutex metricsMutex;
    std::vector<ViewerBridgeClient> clients;
    std::deque<SimulationCommand> commands;
    ViewerBridgeStats metrics;

    // Snapshot layout tracking (sim thread only): the id advances whenever
    // the set of bodies or their static fields change.
    uint64_t layoutHash;
    uint32_t layoutId;
    char status[256];
#endif
};
