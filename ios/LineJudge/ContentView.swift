import SwiftUI

struct ContentView: View {
    @ObservedObject var webState: WebViewState

    var body: some View {
        ZStack {
            Color(red: 0.047, green: 0.055, blue: 0.075)
                .ignoresSafeArea()

            LineJudgeWebView(state: webState)
                .ignoresSafeArea()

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
            }
        }
        .preferredColorScheme(.dark)
    }
}
