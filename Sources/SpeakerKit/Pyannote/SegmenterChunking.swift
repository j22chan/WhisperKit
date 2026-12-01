//  For licensing see accompanying LICENSE.md file.
//  Copyright © 2026 Argmax, Inc. All rights reserved.

import Foundation

// MARK: - SegmenterAudio

/// Where the segmenter reads its samples from.
enum SegmenterAudio: Sendable {
    /// Already in memory. Chunks are cut straight out of the slice, which is
    /// never copied as a whole.
    case array(ArraySlice<Float>)

    /// Handed over in order, any number of samples at a time, and `nil` once the
    /// audio has ended. Called by one task at a time, never concurrently.
    case stream(@Sendable () async throws -> [Float]?)
}

// MARK: - SegmenterChunker

/// Cuts the segmenter's overlapping chunks in order, one per `next()`.
///
/// The chunks are exactly the ones the segmenter used to cut all at once before
/// inferring any: chunk k starts `strideOffset` samples before chunk k−1 ended
/// and runs for up to `chunkLength` samples, and the last chunk is the first one
/// to reach `count − windowPadding`. Cutting them all up front held every chunk
/// at once, and with full redundancy the chunks overlap, so that was about 1.4
/// copies of the recording (30 s chunks, 21 s apart) on top of the caller's.
///
/// A streamed source is read only as far as the chunk being cut, plus one
/// sample so that "the audio ends exactly here" can be told apart from "it goes
/// on". Nothing before the next chunk's start is kept, so a stream holds about
/// one chunk of samples however long the audio is.
///
/// Not thread-safe: one producer task drives it from start to end.
final class SegmenterChunker: @unchecked Sendable {
    private let chunkLength: Int
    private let strideOffset: Int
    private let windowPadding: Int

    private let array: ArraySlice<Float>?
    private let pull: (@Sendable () async throws -> [Float]?)?

    /// The streamed samples not yet behind every future chunk. `buffer[0]` is
    /// sample `bufferStart` of the audio.
    private var buffer: [Float] = []
    private var bufferStart = 0
    private var exhausted = false

    private var chunkEnd = 0
    private(set) var chunkCount = 0

    init(audio: SegmenterAudio, chunkLength: Int, strideOffset: Int, windowPadding: Int) {
        self.chunkLength = chunkLength
        self.strideOffset = strideOffset
        self.windowPadding = windowPadding
        switch audio {
        case .array(let samples):
            array = samples
            pull = nil
        case .stream(let next):
            array = nil
            pull = next
        }
    }

    /// The samples seen so far: the audio's length once `next()` has returned nil.
    var sampleCount: Int {
        array?.count ?? bufferStart + buffer.count
    }

    func next() async throws -> (index: Int, waveform: [Float])? {
        // The old loop's condition: another chunk while the last one ended
        // before `count − windowPadding`.
        guard try await fill(through: chunkEnd + windowPadding + 1) else { return nil }

        let start = max(chunkEnd - strideOffset, 0)
        _ = try await fill(through: start + chunkLength)
        let end = min(start + chunkLength, sampleCount)

        let waveform: [Float]
        if let array {
            waveform = Array(array[(array.startIndex + start)..<(array.startIndex + end)])
        } else {
            waveform = Array(buffer[(start - bufferStart)..<(end - bufferStart)])
            // The next chunk starts at `end − strideOffset`. Nothing before that
            // is ever read again.
            let keepFrom = max(end - strideOffset, 0)
            if keepFrom > bufferStart {
                buffer.removeFirst(keepFrom - bufferStart)
                bufferStart = keepFrom
            }
        }

        chunkEnd = end
        defer { chunkCount += 1 }
        return (index: chunkCount, waveform: waveform)
    }

    /// Reads until at least `count` samples have been seen or the audio has
    /// ended. True when there are that many.
    private func fill(through count: Int) async throws -> Bool {
        if let pull {
            while !exhausted, sampleCount < count {
                if let more = try await pull() {
                    buffer.append(contentsOf: more)
                } else {
                    exhausted = true
                }
            }
        }
        return sampleCount >= count
    }
}

// MARK: - ChunkBudget

/// A fixed number of slots for chunks between being cut and being embedded.
///
/// The segmenter's workers used to yield into an unbounded stream. When the
/// embedders were the slower stage, every segmenter output waited there, each
/// holding its padded 30 s waveform and every model output, until the whole
/// recording had been segmented. Now the chunker takes a slot before cutting a
/// chunk, and the embedder gives it back once that chunk's embeddings are with
/// the clusterer. With as many slots as there are workers, every worker can
/// still be busy, but no more chunks than that ever exist at once.
///
/// The slots are an `AsyncStream` of tokens, so a waiting taker wakes when one
/// is given back, and `next()` returns nil if the taking task is cancelled.
struct ChunkBudget: Sendable {
    let slots: AsyncStream<Void>
    private let refill: AsyncStream<Void>.Continuation

    init(slots count: Int) {
        (slots, refill) = AsyncStream.makeStream(of: Void.self)
        for _ in 0..<max(1, count) {
            refill.yield(())
        }
    }

    /// Gives back the slot one chunk held.
    func release() {
        refill.yield(())
    }
}
