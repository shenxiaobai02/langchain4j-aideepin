package com.moyz.adi.common.languagemodel;

import com.moyz.adi.common.entity.AiModel;
import com.moyz.adi.common.entity.ModelPlatform;
import com.moyz.adi.common.vo.ChatModelBuilderProperties;
import com.moyz.adi.common.languagemodel.data.LLMException;
import dev.langchain4j.model.TokenCountEstimator;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.StreamingChatModel;
import dev.langchain4j.model.ollama.OllamaChatModel;
import dev.langchain4j.model.ollama.OllamaStreamingChatModel;
import lombok.extern.slf4j.Slf4j;
import org.apache.commons.lang3.StringUtils;

import java.time.Duration;

@Slf4j
public class OllamaLLMService extends AbstractLLMService {

    private static final Duration DEFAULT_TIMEOUT = Duration.ofMinutes(5);
    private static final int MAX_RETRIES = 2;

    public OllamaLLMService(AiModel aiModel, ModelPlatform modelPlatform) {
        super(aiModel, modelPlatform);
    }

    @Override
    public boolean isEnabled() {
        return StringUtils.isNotBlank(platform.getBaseUrl()) && aiModel.getIsEnable();
    }

    @Override
    protected ChatModel doBuildChatModel(ChatModelBuilderProperties properties) {
        try {
            double temperature = properties != null ? properties.getTemperatureWithDefault(0.7) : 0.7;

            log.debug("Building Ollama chat model: baseUrl={}, modelName={}, temperature={}",
                    platform.getBaseUrl(), aiModel.getName(), temperature);

            return OllamaChatModel.builder()
                    .baseUrl(platform.getBaseUrl())
                    .modelName(aiModel.getName())
                    .temperature(temperature)
                    .timeout(DEFAULT_TIMEOUT)
                    .maxRetries(MAX_RETRIES)
                    .build();
        } catch (Exception e) {
            log.error("Failed to build Ollama chat model: baseUrl={}, modelName={}",
                    platform.getBaseUrl(), aiModel.getName(), e);
            throw new RuntimeException("Failed to build Ollama chat model ", e);
        }
    }

    @Override
    public StreamingChatModel buildStreamingChatModel(ChatModelBuilderProperties properties) {
        try {
            double temperature = properties != null ? properties.getTemperatureWithDefault(0.7) : 0.7;

            log.debug("Building Ollama streaming chat model: baseUrl={}, modelName={}, temperature={}",
                    platform.getBaseUrl(), aiModel.getName(), temperature);

            return OllamaStreamingChatModel.builder()
                    .baseUrl(platform.getBaseUrl())
                    .modelName(aiModel.getName())
                    .temperature(temperature)
                    .timeout(DEFAULT_TIMEOUT)
                    .build();
        } catch (Exception e) {
            log.error("Failed to build Ollama streaming chat model: baseUrl={}, modelName={}",
                    platform.getBaseUrl(), aiModel.getName(), e);
            throw new RuntimeException("Failed to build Ollama streaming chat model ", e);
        }
    }

    @Override
    public TokenCountEstimator getTokenEstimator() {
        return null;
    }

    @Override
    protected LLMException parseError(Object error) {
        if (error instanceof Exception e) {
            LLMException llmException = new LLMException();
            String message = e.getMessage();

            if (message != null) {
                if (message.contains("timed out") || message.contains("Timeout")) {
                    log.warn("Ollama request timeout, consider: 1) Check if Ollama service is running 2) Model loading status 3) Increase timeout setting");
                    llmException.setMessage("Ollama 请求超时，请检查：1) Ollama 服务是否正常运行 2) 模型是否已加载完成 3) 系统负载是否过高");
                } else if (message.contains("Connection reset")) {
                    log.warn("Ollama connection reset, please check: 1) Ollama service is running 2) Model is loaded 3) Network connection");
                    llmException.setMessage("与 Ollama 服务的连接被重置，请检查：1) Ollama 服务是否正常运行 2) 模型是否已加载 3) 网络连接是否正常");
                } else {
                    llmException.setMessage(message);
                }
            }

            return llmException;
        }
        return null;
    }
}
