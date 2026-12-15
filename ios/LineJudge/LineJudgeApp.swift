import SwiftUI
import UIKit
import UserNotifications

struct NativePushRegistration: Equatable {
    let token: String
    let environment: String
    let deviceName: String
}

final class AppDelegate: NSObject, UIApplicationDelegate, UNUserNotificationCenterDelegate {
    static var pendingTab: String?
    static var onNavigateTab: ((String) -> Void)?
    static var latestPushRegistration: NativePushRegistration?
    static var onPushRegistration: ((NativePushRegistration) -> Void)?

    func application(
        _ application: UIApplication,
        didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]? = nil
    ) -> Bool {
        let center = UNUserNotificationCenter.current()
        center.delegate = self
        center.requestAuthorization(options: [.alert, .sound, .badge]) { granted, _ in
            guard granted else { return }
            DispatchQueue.main.async {
                UIApplication.shared.registerForRemoteNotifications()
            }
        }
        return true
    }

    func application(_ application: UIApplication, didRegisterForRemoteNotificationsWithDeviceToken deviceToken: Data) {
        let hex = deviceToken.map { String(format: "%02x", $0) }.joined()
        #if DEBUG
        let env = "sandbox"
        #else
        let env = "production"
        #endif
        let reg = NativePushRegistration(token: hex, environment: env, deviceName: UIDevice.current.name)
        Self.latestPushRegistration = reg
        DispatchQueue.main.async {
            Self.onPushRegistration?(reg)
        }
    }

    func application(_ application: UIApplication, didFailToRegisterForRemoteNotificationsWithError error: Error) {
        print("LineJudge APNs registration skipped: \(error.localizedDescription)")
    }

    func userNotificationCenter(
        _ center: UNUserNotificationCenter,
        willPresent notification: UNNotification,
        withCompletionHandler completionHandler: @escaping (UNNotificationPresentationOptions) -> Void
    ) {
        completionHandler([.banner, .sound, .badge])
    }

    func userNotificationCenter(
        _ center: UNUserNotificationCenter,
        didReceive response: UNNotificationResponse,
        withCompletionHandler completionHandler: @escaping () -> Void
    ) {
        let tab = (response.notification.request.content.userInfo["tab"] as? String) ?? "matches"
        Self.pendingTab = tab
        DispatchQueue.main.async {
            Self.onNavigateTab?(tab)
        }
        completionHandler()
    }

    func application(
        _ application: UIApplication,
        configurationForConnecting connectingSceneSession: UISceneSession,
        options: UIScene.ConnectionOptions
    ) -> UISceneConfiguration {
        if let shortcut = options.shortcutItem, let tab = Self.tab(for: shortcut.type) {
            Self.pendingTab = tab
        }
        let config = UISceneConfiguration(name: nil, sessionRole: connectingSceneSession.role)
        config.delegateClass = SceneDelegate.self
        return config
    }

    static func tab(for shortcutType: String) -> String? {
        switch shortcutType {
        case "com.linejudge.court": return "court"
        case "com.linejudge.matches": return "matches"
        case "com.linejudge.coach": return "coach"
        case "com.linejudge.settings": return "settings"
        default: return nil
        }
    }
}

final class SceneDelegate: NSObject, UIWindowSceneDelegate {
    func windowScene(
        _ windowScene: UIWindowScene,
        performActionFor shortcutItem: UIApplicationShortcutItem,
        completionHandler: @escaping (Bool) -> Void
    ) {
        if let tab = AppDelegate.tab(for: shortcutItem.type) {
            AppDelegate.onNavigateTab?(tab)
            completionHandler(true)
        } else {
            completionHandler(false)
        }
    }
}

@main
struct LineJudgeApp: App {
    @UIApplicationDelegateAdaptor(AppDelegate.self) var appDelegate
    @StateObject private var webState = WebViewState()

    var body: some Scene {
        WindowGroup {
            ContentView(webState: webState)
                .onAppear {
                    if let initial = AppDelegate.pendingTab {
                        webState.pendingTab = initial
                        AppDelegate.pendingTab = nil
                    }
                    if let reg = AppDelegate.latestPushRegistration {
                        webState.pushRegistration = reg
                    }
                    AppDelegate.onNavigateTab = { tab in
                        DispatchQueue.main.async { webState.pendingTab = tab }
                    }
                    AppDelegate.onPushRegistration = { reg in
                        DispatchQueue.main.async { webState.pushRegistration = reg }
                    }
                    UNUserNotificationCenter.current().setBadgeCount(0, withCompletionHandler: nil)
                }
                .onOpenURL { url in
                    if url.scheme == "linejudge" {
                        let tab = url.lastPathComponent
                        if !tab.isEmpty {
                            webState.pendingTab = tab
                        }
                    }
                }
        }
    }
}
