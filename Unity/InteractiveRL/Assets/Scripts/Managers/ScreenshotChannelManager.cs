using Unity.MLAgents.SideChannels;
using UnityEngine;

namespace Managers
{
    // Registers the ScreenshotSideChannel. Attach this to any GameObject in
    // the scene and assign the camer you want screenshots taken from.

    public class ScreenshotChannelManager : MonoBehaviour
    {
        [SerializeField] private Camera screenshotCamera;

        private ScreenshotSideChannel channel;

        private void Awake()
        {
            if (screenshotCamera == null)
                screenshotCamera = Camera.main;

            channel = new ScreenshotSideChannel(screenshotCamera);
            SideChannelManager.RegisterSideChannel(channel);
        }

        private void OnDestroy()
        {
            if (channel != null)
                SideChannelManager.UnregisterSideChannel(channel);
        }
    }
}
