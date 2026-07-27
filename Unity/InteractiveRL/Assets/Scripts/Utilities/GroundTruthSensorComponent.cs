using Unity.MLAgents.Sensors;

namespace Agents.Robot
{
    /// <summary>
    /// Adds a SECOND observation stream to PepperAgent, purely for ground-truth
    /// stats.
    /// Only meaningful for the Baseline (autonomous reward) experiment mode;
    /// PepperAgent writes a -1 sentinel row here for Keyboard/VR modes.
    /// Attach this component to the SAME GameObject as PepperAgent.
    /// </summary>
    public class GroundTruthSensorComponent : SensorComponent
    {
        // Must match the number of AddObservation calls in PepperAgent.WriteGroundTruth():
        // [0] npc_task_id, [1] correct_action, [2] distance, [3] wrist_height_true,
        // [4] wrist_to_core_true, [5] pepper_state, [6] npc_state, [7] episode.
        public int observationSize = 8;

        private VectorSensor sensor;

        // PepperAgent writes into this every CollectObservations call.
        public VectorSensor Sensor => sensor;

        public override ISensor[] CreateSensors()
        {
            sensor = new VectorSensor(observationSize, "zzz_GroundTruthSensor");
            return new ISensor[] { sensor };
        }
    }
}
