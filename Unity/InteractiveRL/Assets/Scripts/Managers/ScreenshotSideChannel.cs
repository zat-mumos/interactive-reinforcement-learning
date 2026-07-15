using System;
using Unity.MLAgents.SideChannels;
using UnityEngine;

namespace Managers
{

    // On-demand screenshot channel. Sends nothing unless Python requests a frame
    public class ScreenshotSideChannel : SideChannel
    {
        private readonly Camera screenshotCamera;

        public ScreenshotSideChannel(Camera camera)
        {
            // Must match the UUID used on the Python side exactly.
            ChannelId = new Guid("8e8d2cf6-4a2e-4c33-9d2d-055ada4c1f00");
            screenshotCamera = camera;
        }

        protected override void OnMessageReceived(IncomingMessage msg)
        {
            var request = msg.ReadString();
            if (request != "screenshot" || screenshotCamera == null)
                return;

            byte[] png = CaptureScreenshot();
            using var outMsg = new OutgoingMessage();
            outMsg.SetRawBytes(png);
            QueueMessageToSend(outMsg);
        }

        private byte[] CaptureScreenshot()
        {
            int width = screenshotCamera.pixelWidth;
            int height = screenshotCamera.pixelHeight;

            var rt = new RenderTexture(width, height, 24);
            var prevTarget = screenshotCamera.targetTexture;
            var prevActive = RenderTexture.active;

            screenshotCamera.targetTexture = rt;
            screenshotCamera.Render();
            RenderTexture.active = rt;

            var tex = new Texture2D(width, height, TextureFormat.RGB24, false);
            tex.ReadPixels(new Rect(0, 0, width, height), 0, 0);
            tex.Apply();

            screenshotCamera.targetTexture = prevTarget;
            RenderTexture.active = prevActive;
            UnityEngine.Object.Destroy(rt);

            byte[] pngBytes = tex.EncodeToPNG();
            UnityEngine.Object.Destroy(tex);
            return pngBytes;
        }
    }
}
