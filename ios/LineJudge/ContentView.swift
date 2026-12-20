import SwiftUI

private struct NativeTabItem: Identifiable {
    let id: String
    let label: String
    let symbol: String
}

private let nativeTabs: [NativeTabItem] = [
    NativeTabItem(id: "court", label: "Judge", symbol: "tennisball.fill"),
    NativeTabItem(id: "score", label: "Score", symbol: "sportscourt.fill"),
    NativeTabItem(id: "matches", label: "Replay", symbol: "play.rectangle.fill"),
    NativeTabItem(id: "coach", label: "Coach", symbol: "bubble.left.fill"),
    NativeTabItem(id: "settings", label: "Settings", symbol: "gearshape.fill"),
]

struct ContentView: View {
    @ObservedObject var webState: WebViewState

    var body: some View {
        ZStack(alignment: .bottom) {
            Color(red: 0.024, green: 0.031, blue: 0.059)
                .ignoresSafeArea()

            LineJudgeWebView(state: webState)
                .ignoresSafeArea()

            // Native Apple SwiftUI Floating Glass Tab Bar (automatically hides during full-screen live ball path)
            if webState.isAuthenticated && !webState.isFullScreenLive && !webState.isLoading && webState.loadError == nil {
                HStack(spacing: 2) {
                    ForEach(nativeTabs) { item in
                        let selected = webState.activeTab == item.id
                        Button {
                            NativeCapabilities.shared.triggerHaptic("light")
                            webState.activeTab = item.id
                            webState.pendingTab = item.id
                        } label: {
                            VStack(spacing: 3) {
                                ZStack(alignment: .topTrailing) {
                                    Image(systemName: item.symbol)
                                        .font(.system(size: 18, weight: .semibold))
                                    if item.id == "court" && webState.isRecording {
                                        Circle()
                                            .fill(Color.red)
                                            .frame(width: 7, height: 7)
                                            .offset(x: 5, y: -3)
                                    }
                                }
                                Text(item.label)
                                    .font(.system(size: 10, weight: .semibold))
                                    .lineLimit(1)
                            }
                            .frame(maxWidth: .infinity)
                            .frame(height: 50)
                            .foregroundColor(selected ? Color(red: 0.376, green: 0.647, blue: 0.98) : Color.white.opacity(0.62))
                            .background(
                                RoundedRectangle(cornerRadius: 24, style: .continuous)
                                    .fill(selected ? Color.white.opacity(0.14) : Color.clear)
                            )
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(5)
                .frame(maxWidth: 400)
                .background(.ultraThinMaterial, in: Capsule())
                .overlay(
                    Capsule()
                        .strokeBorder(Color.white.opacity(0.14), lineWidth: 1)
                )
                .shadow(color: Color.black.opacity(0.45), radius: 18, x: 0, y: 10)
                .padding(.horizontal, 14)
                .padding(.bottom, 8)
                .transition(.move(edge: .bottom).combined(with: .opacity))
            }

            if webState.isLoading {
                VStack(spacing: 14) {
                    ProgressView()
                        .progressViewStyle(CircularProgressViewStyle(tint: .white))
                        .scaleEffect(1.3)
                    Text("LineJudge")
                        .font(.system(size: 22, weight: .bold))
                        .foregroundColor(.white)
                    Text("Connecting to court & Spark AI...")
                        .font(.footnote)
                        .foregroundColor(Color.white.opacity(0.65))
                }
                .padding(28)
                .background(Color(red: 0.09, green: 0.11, blue: 0.16).opacity(0.95))
                .cornerRadius(22)
                .frame(maxHeight: .infinity)
            }

            if let err = webState.loadError {
                VStack(spacing: 16) {
                    Image(systemName: "wifi.exclamationmark")
                        .font(.system(size: 40))
                        .foregroundColor(.orange)
                    Text("Unable to Reach LineJudge")
                        .font(.headline)
                        .foregroundColor(.white)
                    Text(err)
                        .font(.footnote)
                        .foregroundColor(Color.white.opacity(0.7))
                        .multilineTextAlignment(.center)
                    Button("Retry Connection") {
                        webState.reloadTrigger = UUID()
                    }
                    .font(.system(size: 16, weight: .bold))
                    .padding(.horizontal, 28)
                    .padding(.vertical, 12)
                    .background(Color.blue)
                    .foregroundColor(.white)
                    .cornerRadius(14)
                }
                .padding(28)
                .frame(maxWidth: 320)
                .background(Color(red: 0.09, green: 0.11, blue: 0.16))
                .cornerRadius(24)
                .frame(maxHeight: .infinity)
            }
        }
        .animation(.spring(response: 0.28, dampingFraction: 0.85), value: webState.isFullScreenLive)
        .preferredColorScheme(.dark)
    }
}
