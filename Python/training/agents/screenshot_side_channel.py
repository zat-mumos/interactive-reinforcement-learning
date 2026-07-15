import uuid

from mlagents_envs.side_channel.side_channel import (
    SideChannel,
    IncomingMessage,
    OutgoingMessage,
)

# Must match the Guid used in ScreenshotSideChannel.cs exactly.
SCREENSHOT_CHANNEL_ID = uuid.UUID("8e8d2cf6-4a2e-4c33-9d2d-055ada4c1f00")


class ScreenshotSideChannel(SideChannel):

    # On-demand screenshot channel:nothing is sent unless request_screenshot() is called.

    def __init__(self):
        super().__init__(SCREENSHOT_CHANNEL_ID)
        self._pending_bytes = None

    def on_message_received(self, msg: IncomingMessage) -> None:
        self._pending_bytes = msg.get_raw_bytes()

    def request_screenshot(self):
        self._pending_bytes = None
        msg = OutgoingMessage()
        msg.write_string("screenshot")
        super().queue_message_to_send(msg)

    def get_screenshot_bytes(self):
        return self._pending_bytes
