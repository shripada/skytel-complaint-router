// The 7 queues, in the order the model was trained with (config.json id2label).
export const QUEUES = {
  network: { name: "Network", detail: "No signal, call drops", colour: "var(--q-network)" },
  mobile_data: { name: "Mobile data", detail: "Slow or no internet on the phone", colour: "var(--q-data)" },
  recharge_plan: { name: "Recharge & plan", detail: "Recharge failed, plan benefits", colour: "var(--q-recharge)" },
  billing: { name: "Billing", detail: "Wrong or extra charges", colour: "var(--q-billing)" },
  sim_porting: { name: "SIM & porting", detail: "SIM blocked, port in or out, eSIM", colour: "var(--q-sim)" },
  broadband: { name: "Broadband", detail: "Home fibre, router, technician", colour: "var(--q-broadband)" },
  customer_care: { name: "Customer care", detail: "Staff, callbacks, escalation", colour: "var(--q-care)" },
};

export const QUEUE_IDS = Object.keys(QUEUES);

// Below this confidence, the app suggests a person checks the routing.
export const CHECK_BELOW = 0.9;
