package com.moyz.adi.common.languagemodel;

import com.moyz.adi.common.entity.AiModel;
import com.moyz.adi.common.entity.ModelPlatform;
import com.moyz.adi.common.enums.ErrorEnum;
import com.moyz.adi.common.exception.BaseException;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.ollama.OllamaEmbeddingModel;
import lombok.extern.slf4j.Slf4j;
import org.apache.commons.lang3.StringUtils;

import java.time.Duration;

@Slf4j
public class OllamaEmbeddingModelService extends AbstractEmbeddingModelService {

    private static final Duration DEFAULT_TIMEOUT = Duration.ofMinutes(2);

    public OllamaEmbeddingModelService(AiModel model, ModelPlatform modelPlatform) {
        super(model, modelPlatform);
    }

    @Override
    public EmbeddingModel buildModel() {
        if (StringUtils.isBlank(platform.getBaseUrl())) {
            log.error("Ollama base URL is not configured");
            throw new BaseException(ErrorEnum.B_LLM_SECRET_KEY_NOT_SET);
        }

        try {
            log.info("Building Ollama embedding model: baseUrl={}, modelName={}",
                    platform.getBaseUrl(), aiModel.getName());

            OllamaEmbeddingModel model = OllamaEmbeddingModel.builder()
                    .baseUrl(platform.getBaseUrl())
                    .modelName(aiModel.getName())
                    .timeout(DEFAULT_TIMEOUT)
                    .build();

            log.info("Ollama embedding model built successfully");
            return model;
        } catch (Exception e) {
            log.error("Failed to build Ollama embedding model: baseUrl={}, modelName={}",
                    platform.getBaseUrl(), aiModel.getName(), e);
            throw new RuntimeException("Failed to build Ollama embedding model", e);
        }
    }
}
