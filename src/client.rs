use crate::types::{Catalog, Provider};
use reqwest::blocking::Client as HttpClient;
use thiserror::Error;

/// Default URL for the catalog service. The user hosts the configs
/// themselves; this is the default the client falls back to.
pub const DEFAULT_URL: &str = "https://selune.shuvarie.org/providers.json";

/// Error returned when the catalog service cannot be reached or parsed.
#[derive(Debug, Error)]
pub enum ClientError {
    #[error("failed to build request: {0}")]
    Request(#[from] reqwest::Error),
    #[error("unexpected status code: {0}")]
    Status(u16),
    #[error("failed to decode response: {0}")]
    Decode(#[from] serde_json::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

/// A client for the catalog service, mirroring Catwalk's `Client`.
pub struct Client {
    url: String,
    http: HttpClient,
}

impl Client {
    /// Create a client using the `CATALOG_URL` environment variable, falling
    /// back to [`DEFAULT_URL`].
    pub fn new() -> Self {
        let url = std::env::var("CATALOG_URL").unwrap_or_else(|_| DEFAULT_URL.to_string());
        Self::new_with_url(&url)
    }

    /// Create a client with a specific catalog URL.
    pub fn new_with_url(url: &str) -> Self {
        Self {
            url: url.trim_end_matches('/').to_string(),
            http: HttpClient::new(),
        }
    }

    /// Set the catalog URL.
    pub fn set_url(&mut self, url: &str) {
        self.url = url.trim_end_matches('/').to_string();
    }

    /// Retrieve the registry document from the service.
    pub fn get_catalog(&self) -> Result<Catalog, ClientError> {
        let response = self.http.get(&self.url).send()?;
        if response.status() != 200 {
            return Err(ClientError::Status(response.status().as_u16()));
        }
        Ok(response.json()?)
    }

    /// Retrieve all available providers from the service.
    pub fn get_providers(&self) -> Result<Vec<Provider>, ClientError> {
        Ok(self.get_catalog()?.providers)
    }

    /// Save a catalog document to a local file as JSON.
    pub fn save_catalog_to_local(&self, path: &str, catalog: &Catalog) -> Result<(), ClientError> {
        let json = serde_json::to_string_pretty(catalog)?;
        std::fs::write(path, json)?;
        Ok(())
    }

    /// Load a catalog document from a local JSON file.
    pub fn load_catalog_from_local(&self, path: &str) -> Result<Catalog, ClientError> {
        let json = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&json)?)
    }

    /// Save the given providers to a local file as JSON.
    pub fn save_to_local(&self, path: &str, providers: &[Provider]) -> Result<(), ClientError> {
        let catalog = Catalog {
            deploy_tag: None,
            providers: providers.to_vec(),
        };
        self.save_catalog_to_local(path, &catalog)
    }

    /// Load providers from a local JSON file.
    pub fn load_from_local(&self, path: &str) -> Result<Vec<Provider>, ClientError> {
        Ok(self.load_catalog_from_local(path)?.providers)
    }
}

impl Default for Client {
    fn default() -> Self {
        Self::new()
    }
}
