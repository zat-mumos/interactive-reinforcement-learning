using Tasks;
using UnityEngine;

namespace Agents.NPC
{
    public class TaskSpot : MonoBehaviour
    {
        [Header("Task")]
        public NPCTask task;

        [Header("Trigger Settings")]
        public string playerTag = "Player";

        [Header("Visual Feedback")]
        [SerializeField] private Renderer spotRenderer;
        [SerializeField] private Color inRangeColor   = Color.green;
        [SerializeField] private Color outOfRangeColor = Color.white;

        public bool PlayerInRange { get; private set; } = false;

        void Start()
        {
            // Auto-grab renderer on this object if not assigned
            if (spotRenderer == null)
                spotRenderer = GetComponentInChildren<Renderer>();

            SetColor(outOfRangeColor);

            // Warn if no trigger collider found
            bool hasTrigger = false;
            foreach (var col in GetComponents<Collider>())
                if (col.isTrigger) { hasTrigger = true; break; }
            if (!hasTrigger)
                Debug.LogWarning($"[TaskSpot] '{name}' has no trigger collider. Add one and tick Is Trigger.");
        }

        void OnTriggerEnter(Collider other)
        {
            if (!other.CompareTag(playerTag)) return;
            PlayerInRange = true;
            SetColor(inRangeColor);
            Debug.Log($"[TaskSpot] Player entered: {task?.taskName}");
        }

        void OnTriggerExit(Collider other)
        {
            if (!other.CompareTag(playerTag)) return;
            PlayerInRange = false;
            SetColor(outOfRangeColor);
            Debug.Log($"[TaskSpot] Player exited: {task?.taskName}");
        }

        private void SetColor(Color color)
        {
            if (spotRenderer != null)
                spotRenderer.material.color = color;
        }
        
    }
}