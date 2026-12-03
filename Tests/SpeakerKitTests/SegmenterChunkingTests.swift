//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2026 Argmax, Inc. All rights reserved.

import XCTest
import WhisperKit
@testable import SpeakerKit

/// The segmenter's output can only stay the same if its chunks do, so these pin
/// `SegmenterChunker` to the loop it replaced, which cut every chunk up front.
final class SegmenterChunkingTests: XCTestCase {

    /// The loop `SpeakerSegmenterModel.predict` ran before chunks were cut lazily, verbatim.
    private func upFrontChunks(_ audioArray: [Float], chunkLength maxChunkLength: Int, strideOffset chunkStrideOffset: Int, windowPadding: Int) -> [(index: Int, waveform: [Float])] {
        var chunkEndIndex = 0
        let audioArrayCount = audioArray.count
        let maxIndex = audioArrayCount - windowPadding
        var chunks: [(index: Int, waveform: [Float])] = []
        var chunkIndex = 0
        while chunkEndIndex < maxIndex {
            let chunkStartIndex = max(chunkEndIndex - chunkStrideOffset, 0)
            chunkEndIndex = min(chunkStartIndex + maxChunkLength, audioArrayCount)
            let chunk = Array(audioArray[chunkStartIndex..<chunkEndIndex])
            chunks.append((index: chunkIndex, waveform: chunk))
            chunkIndex += 1
        }
        return chunks
    }

    private func drain(_ chunker: SegmenterChunker) async throws -> [(index: Int, waveform: [Float])] {
        var chunks: [(index: Int, waveform: [Float])] = []
        while let chunk = try await chunker.next() {
            chunks.append(chunk)
        }
        return chunks
    }

    /// Hands `samples` over `sliceSize` at a time.
    private func stream(_ samples: [Float], sliceSize: Int) -> @Sendable () async throws -> [Float]? {
        final class Cursor: @unchecked Sendable { var position = 0 }
        let cursor = Cursor()
        return {
            guard cursor.position < samples.count else { return nil }
            let end = min(cursor.position + sliceSize, samples.count)
            defer { cursor.position = end }
            return Array(samples[cursor.position..<end])
        }
    }

    private func assertSameChunks(_ actual: [(index: Int, waveform: [Float])], _ expected: [(index: Int, waveform: [Float])], _ label: String) {
        XCTAssertEqual(actual.map(\.index), expected.map(\.index), label)
        XCTAssertEqual(actual.map(\.waveform), expected.map(\.waveform), label)
    }

    func testChunksMatchTheUpFrontLoop() async throws {
        // Small numbers with the real proportions (30 s chunks, 9 s overlap), and
        // every length around the boundaries: shorter than one chunk, exactly
        // one, exactly n strides, and one sample either side.
        let chunkLength = 30
        let strideOffset = 9
        let stride = chunkLength - strideOffset
        let edges = [chunkLength, chunkLength + stride, chunkLength + 4 * stride]
        let lengths = [0, 1, 7, 29] + edges.flatMap { [$0 - 1, $0, $0 + 1] } + [200, 1_000]

        for length in lengths {
            let samples = (0..<length).map { Float($0) }
            for windowPadding in [0, 1, 5] {
                for offset in [strideOffset, 0] {
                    let expected = upFrontChunks(samples, chunkLength: chunkLength, strideOffset: offset, windowPadding: windowPadding)
                    let label = "length \(length), padding \(windowPadding), offset \(offset)"

                    let fromArray = SegmenterChunker(audio: .array(samples[...]), chunkLength: chunkLength, strideOffset: offset, windowPadding: windowPadding)
                    assertSameChunks(try await drain(fromArray), expected, label + ", array")
                    XCTAssertEqual(fromArray.sampleCount, length, label)

                    // Slices smaller than, equal to and larger than a chunk, and
                    // ones that never line up with a chunk edge.
                    for sliceSize in [1, 7, chunkLength, 64, 10_000] {
                        let fromStream = SegmenterChunker(audio: .stream(stream(samples, sliceSize: sliceSize)), chunkLength: chunkLength, strideOffset: offset, windowPadding: windowPadding)
                        assertSameChunks(try await drain(fromStream), expected, label + ", slices of \(sliceSize)")
                        XCTAssertEqual(fromStream.sampleCount, length, label + ", slices of \(sliceSize)")
                    }
                }
            }
        }
    }

    func testAnArraySliceIsChunkedFromItsOwnStart() async throws {
        let samples = (0..<300).map { Float($0) }
        let chunker = SegmenterChunker(audio: .array(samples[100..<250]), chunkLength: 30, strideOffset: 9, windowPadding: 0)
        let expected = upFrontChunks(Array(samples[100..<250]), chunkLength: 30, strideOffset: 9, windowPadding: 0)
        assertSameChunks(try await drain(chunker), expected, "slice 100..<250")
    }

    func testAStreamErrorIsThrown() async throws {
        struct ReadFailed: Error {}
        let chunker = SegmenterChunker(audio: .stream { throw ReadFailed() }, chunkLength: 30, strideOffset: 9, windowPadding: 0)
        do {
            _ = try await chunker.next()
            XCTFail("expected the source's error")
        } catch is ReadFailed {}
    }

    /// `concurrentEmbedderWorkers: 0` would leave nobody to give budget slots back, and diarization would never
    /// finish, so the diarizer runs at least one embedder. Checked with a deadline rather than awaited, because the
    /// hang would be inside the diarizer's own task, which cancelling this one doesn't reach.
    func testZeroEmbedderWorkersStillFinish() async throws {
        guard let url = Bundle.module.url(forResource: "VADAudio", withExtension: "wav") else {
            throw XCTSkip("Audio file VADAudio.wav not found in test bundle")
        }
        let clip = AudioProcessor.convertBufferToArray(buffer: try AudioProcessor.loadAudio(fromPath: url.path))
        // About 3 minutes, so there are more chunks than the budget has slots.
        let audioArray = Array(repeating: clip, count: 7).flatMap { $0 }
        let reference = try await SpeakerKit().diarize(audioArray: audioArray)

        let config = PyannoteConfig()
        config.concurrentEmbedderWorkers = 0
        let speakerKit = try await SpeakerKit(config)

        let fromArray = try await value(of: Task { try await speakerKit.diarize(audioArray: audioArray) }, within: 60)
        let fromStream = try await value(of: Task { [samples = stream(audioArray, sliceSize: 21_845)] in
            try await speakerKit.diarize(expectedSampleCount: audioArray.count, nextSamples: samples)
        }, within: 60)

        func describe(_ result: DiarizationResult?) -> [String]? {
            result?.segments.map { "\($0.speaker) \($0.startFrame) \($0.endFrame)" }
        }
        XCTAssertNotNil(fromArray, "diarize(audioArray:) didn't finish with zero embedder workers")
        XCTAssertNotNil(fromStream, "streamed diarize didn't finish with zero embedder workers")
        XCTAssertEqual(describe(fromArray), describe(reference))
        XCTAssertEqual(describe(fromStream), describe(reference))
    }

    /// The task's value, or nil if it hasn't finished within `seconds` (the task is then left running).
    private func value<T: Sendable>(of task: Task<T, Error>, within seconds: TimeInterval) async throws -> T? {
        let box = ResultBox<T>()
        Task { await box.set(await task.result) }
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if let result = await box.result {
                return try result.get()
            }
            try await Task.sleep(nanoseconds: 50_000_000)
        }
        return nil
    }

    func testTheBudgetHandsOutOnlyItsSlotsUntilOneComesBack() async throws {
        let budget = ChunkBudget(slots: 2)
        var slots = budget.slots.makeAsyncIterator()
        _ = await slots.next()
        _ = await slots.next()

        // Both slots taken: a third taker waits until one is given back.
        let third = Task {
            var slots = budget.slots.makeAsyncIterator()
            return await slots.next() != nil
        }
        try await Task.sleep(nanoseconds: 50_000_000)
        budget.release()
        let gotThird = await third.value
        XCTAssertTrue(gotThird)
    }

    func testAWaitingTakerIsReleasedByCancellation() async throws {
        let budget = ChunkBudget(slots: 1)
        var slots = budget.slots.makeAsyncIterator()
        _ = await slots.next()

        let waiter = Task {
            var slots = budget.slots.makeAsyncIterator()
            return await slots.next()
        }
        try await Task.sleep(nanoseconds: 50_000_000)
        waiter.cancel()
        let slot = await waiter.value
        XCTAssertNil(slot, "a cancelled taker must stop waiting, or the segmenter could hang on cancel")
    }
}

private actor ResultBox<T: Sendable> {
    private(set) var result: Result<T, Error>?

    func set(_ result: Result<T, Error>) {
        self.result = result
    }
}
