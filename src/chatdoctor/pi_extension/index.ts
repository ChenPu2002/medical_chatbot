/**
 * ChatDoctor Medical Agent Extension for `pi`.
 *
 * Registers:
 * 1. First-class DeepSeek (and optional custom OpenAI-compatible) providers so
 *    ChatDoctor works out of the box with `DEEPSEEK_API_KEY` or custom endpoints.
 * 2. Four read-only, sandboxed clinical tools backed by ChatDoctor's local
 *    Python engine (`python -m chatdoctor.tools <tool>`):
 *    - `predict_disease`
 *    - `lookup_medicine`
 *    - `search_medical_kb`
 *    - `generate_visit_brief`
 */

import { spawn } from "node:child_process";
import { Type } from "@earendil-works/pi-ai";
import { defineTool, type ExtensionAPI } from "@earendil-works/pi-coding-agent";

interface PythonToolEnvelope {
	ok: boolean;
	tool: string;
	data?: Record<string, unknown>;
	error?: string;
}

const READ_ONLY_ANNOTATIONS = {
	readOnlyHint: true,
	destructiveHint: false,
	idempotentHint: true,
	openWorldHint: false,
} as const;

function resolvePythonBin(): string {
	return process.env.CHATDOCTOR_PYTHON?.trim() || "python3";
}

function runPythonMedicalTool(
	toolName: string,
	args: Record<string, unknown>,
	signal?: AbortSignal,
): Promise<Record<string, unknown>> {
	return new Promise((resolve, reject) => {
		if (signal?.aborted) {
			reject(new Error(`Tool ${toolName} aborted before execution.`));
			return;
		}

		const pythonBin = resolvePythonBin();
		const child = spawn(pythonBin, ["-m", "chatdoctor.tools", toolName], {
			stdio: ["pipe", "pipe", "pipe"],
			env: process.env,
		});

		let stdout = "";
		let stderr = "";
		let settled = false;

		const finish = (err?: Error, data?: Record<string, unknown>) => {
			if (settled) return;
			settled = true;
			if (signal) {
				signal.removeEventListener("abort", onAbort);
			}
			if (err) {
				reject(err);
			} else {
				resolve(data ?? {});
			}
		};

		const onAbort = () => {
			child.kill("SIGTERM");
			finish(new Error(`Tool ${toolName} was aborted.`));
		};

		if (signal) {
			signal.addEventListener("abort", onAbort, { once: true });
		}

		child.stdout.setEncoding("utf8");
		child.stderr.setEncoding("utf8");
		child.stdout.on("data", (chunk: string) => {
			stdout += chunk;
		});
		child.stderr.on("data", (chunk: string) => {
			stderr += chunk;
		});
		child.on("error", (err: Error) => {
			finish(new Error(`Failed to invoke ${pythonBin} -m chatdoctor.tools ${toolName}: ${err.message}`));
		});
		child.on("close", (code) => {
			const trimmed = stdout.trim();
			if (!trimmed) {
				finish(
					new Error(
						`Medical tool ${toolName} exited with code ${code ?? -1}: ${stderr.trim() || "empty stdout"}`,
					),
				);
				return;
			}
			try {
				const envelope = JSON.parse(trimmed) as PythonToolEnvelope;
				if (!envelope.ok) {
					finish(new Error(envelope.error || `Medical tool ${toolName} failed.`));
					return;
				}
				finish(undefined, envelope.data ?? {});
			} catch (parseErr) {
				const msg = parseErr instanceof Error ? parseErr.message : String(parseErr);
				finish(new Error(`Invalid JSON from ${toolName}: ${msg}`));
			}
		});

		child.stdin.write(JSON.stringify(args));
		child.stdin.end();
	});
}

function registerProviders(pi: ExtensionAPI): void {
	const deepseekBaseUrl = process.env.DEEPSEEK_BASE_URL?.trim() || "https://api.deepseek.com";
	pi.registerProvider("deepseek", {
		name: "DeepSeek",
		baseUrl: deepseekBaseUrl,
		apiKey: "$DEEPSEEK_API_KEY",
		api: "openai-completions",
		models: [
			{
				type: "chat",
				id: "deepseek-chat",
				name: "DeepSeek Chat",
				reasoning: false,
				input: ["text"],
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
				contextWindow: 128000,
				maxTokens: 8192,
			},
			{
				type: "chat",
				id: "deepseek-reasoner",
				name: "DeepSeek Reasoner",
				reasoning: true,
				input: ["text"],
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
				contextWindow: 128000,
				maxTokens: 8192,
			},
		],
	});

	const customBaseUrl = process.env.CHATDOCTOR_CUSTOM_BASE_URL?.trim();
	const customModel = process.env.CHATDOCTOR_CUSTOM_MODEL?.trim();
	if (customBaseUrl && customModel) {
		pi.registerProvider("chatdoctor-custom", {
			name: "Custom OpenAI-Compatible",
			baseUrl: customBaseUrl,
			apiKey: "$OPENAI_API_KEY",
			api: "openai-completions",
			models: [
				{
					type: "chat",
					id: customModel,
					name: customModel,
					reasoning: false,
					input: ["text"],
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
					contextWindow: 128000,
					maxTokens: 8192,
				},
			],
		});
	}
}

const predictDiseaseTool = defineTool({
	name: "predict_disease",
	label: "Predict Disease (Local ML)",
	description:
		"Run ChatDoctor's local Random Forest disease classifier on a list of English symptom phrases. " +
		"Fuzzy-corrects typos, returns top-K candidate conditions with confidence, descriptions, precautions, " +
		"and high-signal discriminative follow-up symptoms to ask the user next.",
	annotations: READ_ONLY_ANNOTATIONS,
	parameters: Type.Object({
		symptoms: Type.Array(Type.String(), {
			description: "List of symptom phrases in English (e.g. ['high fever', 'headache', 'chills']).",
			minItems: 1,
		}),
		top_k: Type.Optional(
			Type.Integer({
				description: "Maximum candidate diseases to return (1-10, default 5).",
				minimum: 1,
				maximum: 10,
			}),
		),
	}),
	async execute(_toolCallId, params, signal) {
		const data = await runPythonMedicalTool(
			"predict_disease",
			{ symptoms: params.symptoms, top_k: params.top_k ?? 5 },
			signal,
		);
		return {
			content: [{ type: "text", text: JSON.stringify(data, null, 2) }],
			details: { tool: "predict_disease", ...data },
		};
	},
});

const lookupMedicineTool = defineTool({
	name: "lookup_medicine",
	label: "Lookup Medicine",
	description:
		"Search ChatDoctor's local medicine catalog by drug brand/generic name or documented indication " +
		"(e.g. 'paracetamol', 'ibuprofen', 'fever'). Returns matching medicines and documented uses.",
	annotations: READ_ONLY_ANNOTATIONS,
	parameters: Type.Object({
		query: Type.String({
			description: "Medicine name or clinical indication to search in the local catalog.",
			minLength: 1,
		}),
		limit: Type.Optional(
			Type.Integer({
				description: "Maximum number of medicine entries to return (1-25, default 10).",
				minimum: 1,
				maximum: 25,
			}),
		),
	}),
	async execute(_toolCallId, params, signal) {
		const data = await runPythonMedicalTool(
			"lookup_medicine",
			{ query: params.query, limit: params.limit ?? 10 },
			signal,
		);
		return {
			content: [{ type: "text", text: JSON.stringify(data, null, 2) }],
			details: { tool: "lookup_medicine", ...data },
		};
	},
});

const searchMedicalKbTool = defineTool({
	name: "search_medical_kb",
	label: "Search Medical KB (Local RAG)",
	description:
		"Search ChatDoctor's local TF-IDF medical knowledge base (built-in knowledge graph triples and " +
		"any user-mounted RAG_CORPUS_DIR notes) for supporting medical facts with source provenance.",
	annotations: READ_ONLY_ANNOTATIONS,
	parameters: Type.Object({
		query: Type.String({
			description: "Medical topic, symptom cluster, condition, or treatment query in English.",
			minLength: 1,
		}),
		top_k: Type.Optional(
			Type.Integer({
				description: "Maximum number of knowledge snippets to return (1-10, default 5).",
				minimum: 1,
				maximum: 10,
			}),
		),
	}),
	async execute(_toolCallId, params, signal) {
		const data = await runPythonMedicalTool(
			"search_medical_kb",
			{ query: params.query, top_k: params.top_k ?? 5 },
			signal,
		);
		return {
			content: [{ type: "text", text: JSON.stringify(data, null, 2) }],
			details: { tool: "search_medical_kb", ...data },
		};
	},
});

const generateVisitBriefTool = defineTool({
	name: "generate_visit_brief",
	label: "Generate Pre-Visit Brief",
	description:
		"Create a structured Pre-Visit Clinical Brief summarizing chief complaint, symptoms, " +
		"non-diagnostic differential considerations, medication notes, urgent red-flag warnings, " +
		"and concrete questions for the patient to ask their doctor.",
	annotations: READ_ONLY_ANNOTATIONS,
	parameters: Type.Object({
		chief_complaint: Type.String({
			description: "Short headline of the primary reason for the consultation.",
			minLength: 1,
		}),
		duration: Type.Optional(
			Type.String({
				description: "How long symptoms have lasted or their progression timeline.",
			}),
		),
		symptoms: Type.Array(Type.String(), {
			description: "List of reported symptoms.",
		}),
		suspected_conditions: Type.Optional(
			Type.Array(
				Type.Object({
					name: Type.String({ description: "Condition name." }),
					likelihood: Type.Optional(Type.String({ description: "Relative likelihood or model score." })),
					note: Type.Optional(Type.String({ description: "Short clinical rationale." })),
				}),
				{ description: "Non-diagnostic differential considerations." },
			),
		),
		red_flags: Type.Optional(
			Type.Array(Type.String(), {
				description: "Urgent warning signs that require immediate medical attention.",
			}),
		),
		suggested_questions: Type.Optional(
			Type.Array(Type.String(), {
				description: "Helpful questions the patient can ask their clinician.",
			}),
		),
		medication_notes: Type.Optional(
			Type.Array(Type.String(), {
				description: "Current medications, OTC options discussed, or drug safety reminders.",
			}),
		),
	}),
	async execute(_toolCallId, params, signal) {
		const data = await runPythonMedicalTool("generate_visit_brief", params, signal);
		const markdown = typeof data.markdown === "string" ? data.markdown : JSON.stringify(data, null, 2);
		return {
			content: [{ type: "text", text: markdown }],
			details: { tool: "generate_visit_brief", ...data },
		};
	},
});

export default function chatDoctorExtension(pi: ExtensionAPI): void {
	registerProviders(pi);
	pi.registerTool(predictDiseaseTool);
	pi.registerTool(lookupMedicineTool);
	pi.registerTool(searchMedicalKbTool);
	pi.registerTool(generateVisitBriefTool);
}
