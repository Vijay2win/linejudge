import AVFoundation
import Foundation
import Photos
import UIKit
import UserNotifications

@MainActor
final class NativeCapabilities {
    static let shared = NativeCapabilities()
    private let synthesizer = AVSpeechSynthesizer()

    func triggerHaptic(_ style: String) {
        switch style {
        case "heavy":
            let gen = UIImpactFeedbackGenerator(style: .heavy)
            gen.prepare()
            gen.impactOccurred()
        case "medium":
            let gen = UIImpactFeedbackGenerator(style: .medium)
            gen.prepare()
            gen.impactOccurred()
        case "success":
            let gen = UINotificationFeedbackGenerator()
            gen.prepare()
            gen.notificationOccurred(.success)
        case "warning":
            let gen = UINotificationFeedbackGenerator()
            gen.prepare()
            gen.notificationOccurred(.warning)
        case "error":
            let gen = UINotificationFeedbackGenerator()
            gen.prepare()
            gen.notificationOccurred(.error)
        default:
            let gen = UIImpactFeedbackGenerator(style: .light)
            gen.prepare()
            gen.impactOccurred()
        }
    }

    func setKeepAwake(_ enabled: Bool) {
        UIApplication.shared.isIdleTimerDisabled = enabled
    }

    func speak(_ text: String) {
        let clean = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { return }
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playback, mode: .spokenAudio, options: [.duckOthers, .mixWithOthers])
            try session.setActive(true)
        } catch {
            // continue
        }
        if synthesizer.isSpeaking {
            synthesizer.stopSpeaking(at: .immediate)
        }
        let isStopCall = clean.uppercased().contains("FAULT") || clean.uppercased().contains("OUT")
        let utterance = AVSpeechUtterance(string: clean)
        // High-projection cadence & pitch on FAULT/OUT so players hear across the court
        utterance.rate = isStopCall ? 0.47 : 0.54
        utterance.pitchMultiplier = isStopCall ? 1.12 : 1.0
        utterance.volume = 1.0
        utterance.voice = AVSpeechSynthesisVoice(language: "en-US")
        synthesizer.speak(utterance)
    }

    func saveVideoToPhotos(base64: String, filename: String) async -> Bool {
        guard let data = Data(base64Encoded: base64, options: .ignoreUnknownCharacters) else {
            return false
        }
        let safeName = filename.isEmpty ? "linejudge_match_\(Int(Date().timeIntervalSince1970)).mp4" : filename
        let tempURL = FileManager.default.temporaryDirectory.appendingPathComponent(safeName)
        do {
            try data.write(to: tempURL, options: .atomic)
        } catch {
            return false
        }
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else {
            try? FileManager.default.removeItem(at: tempURL)
            return false
        }
        return await withCheckedContinuation { cont in
            PHPhotoLibrary.shared().performChanges({
                PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: tempURL)
            }) { success, _ in
                try? FileManager.default.removeItem(at: tempURL)
                cont.resume(returning: success)
            }
        }
    }

    func postLocalNotification(id: String, title: String, body: String, tab: String) {
        let content = UNMutableNotificationContent()
        content.title = String(title.prefix(120))
        content.body = String(body.prefix(240))
        content.sound = .default
        content.userInfo = ["tab": tab]
        let reqId = id.isEmpty ? "linejudge_\(UUID().uuidString)" : id
        UNUserNotificationCenter.current().add(
            UNNotificationRequest(identifier: reqId, content: content, trigger: nil),
            withCompletionHandler: nil
        )
    }
}
